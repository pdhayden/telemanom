import os
import logging

# suppress tensorflow CPU speedup warnings; must be set before tensorflow is
# imported or it has no effect
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
import keras
from keras.callbacks import EarlyStopping
from keras.layers import LSTM, Dense, Dropout, Input

logger = logging.getLogger('telemanom')

# allocate GPU memory as needed instead of reserving the whole card up front
# (the up-front reservation fails with out-of-memory errors under WSL)
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)


class Model:
    def __init__(self, config, run_id, channel):
        """
        Loads/trains RNN and predicts future telemetry values for a channel.

        Args:
            config (obj): Config object containing parameters for processing
                and model training
            run_id (str): Datetime referencing set of predictions in use
            channel (obj): Channel class object containing train/test data
                for X,y for a single channel

        Attributes:
            config (obj): see Args
            chan_id (str): channel id
            run_id (str): see Args
            y_hat (arr): predicted channel values
            model (obj): trained RNN model for predicting channel values
        """

        self.config = config
        self.chan_id = channel.id
        self.run_id = run_id
        self.y_hat = np.array([])
        self.model = None

        if not self.config.train:
            try:
                self.load(channel)
            except FileNotFoundError as e:
                logger.warning('Training new model, {}'.format(e))
                self.train_new(channel)
                self.save()
        else:
            self.train_new(channel)
            self.save()

    def load(self, channel):
        """
        Load model for channel.

        Args:
            channel (obj): Channel class object containing train/test data
                for X,y for a single channel
        """

        # prefer the native .keras format; fall back to legacy .h5 models
        base = os.path.join('data', self.config.use_id, 'models', self.chan_id)
        for path in (base + '.keras', base + '.h5'):
            if not os.path.exists(path):
                continue
            logger.info('Loading pre-trained model from {}'.format(path))
            try:
                self.model = keras.models.load_model(path)
            except (TypeError, ValueError) as e:
                if not path.endswith('.h5'):
                    raise
                # .h5 files saved by old Keras 2 versions (e.g. the original
                # 2018 run) store an architecture config Keras 3 can't parse;
                # rebuild the architecture and load only the weights
                logger.info('Rebuilding legacy model and loading weights '
                            'only ({}: {})'.format(type(e).__name__, e))
                self.model = self.build(channel.X_train.shape[2])
                self.model.load_weights(path)
            return
        raise FileNotFoundError('couldn\'t find existing model at {}.keras '
                                'or .h5'.format(base))

    def build(self, n_features):
        """
        Build and compile the LSTM model specified in config.yaml.

        Args:
            n_features (int): number of input features per timestep

        Returns:
            model (obj): compiled, untrained keras model
        """

        model = keras.Sequential([
            Input(shape=(None, n_features)),
            LSTM(self.config.layers[0], return_sequences=True),
            Dropout(self.config.dropout),
            LSTM(self.config.layers[1], return_sequences=False),
            Dropout(self.config.dropout),
            Dense(self.config.n_predictions, activation='linear'),
        ], name=self.chan_id)

        model.compile(loss=self.config.loss_metric,
                      optimizer=self.config.optimizer)
        return model

    def train_new(self, channel):
        """
        Train LSTM model according to specifications in config.yaml.

        Args:
            channel (obj): Channel class object containing train/test data
                for X,y for a single channel
        """

        cbs = [EarlyStopping(monitor='val_loss',
                             patience=self.config.patience,
                             min_delta=self.config.min_delta,
                             verbose=0)]

        self.model = self.build(channel.X_train.shape[2])

        self.model.fit(channel.X_train,
                       channel.y_train,
                       batch_size=self.config.lstm_batch_size,
                       epochs=self.config.epochs,
                       validation_split=self.config.validation_split,
                       callbacks=cbs,
                       verbose=1)

    def save(self):
        """
        Save trained model.
        """

        self.model.save(os.path.join('data', self.run_id, 'models',
                                     '{}.keras'.format(self.chan_id)))

    def aggregate_predictions(self, y_hat_batch, method='first'):
        """
        Aggregates predictions for each timestep. When predicting n steps
        ahead where n > 1, will end up with multiple predictions for a
        timestep.

        Args:
            y_hat_batch (arr): predictions shape (<batch length>, <n_preds)
            method (string): indicates how to aggregate for a timestep - "first"
                or "mean"
        """

        agg_y_hat_batch = np.array([])

        for t in range(len(y_hat_batch)):

            start_idx = t - self.config.n_predictions
            start_idx = start_idx if start_idx >= 0 else 0

            # predictions pertaining to a specific timestep lie along diagonal
            y_hat_t = np.flipud(y_hat_batch[start_idx:t+1]).diagonal()

            if method == 'first':
                agg_y_hat_batch = np.append(agg_y_hat_batch, [y_hat_t[0]])
            elif method == 'mean':
                agg_y_hat_batch = np.append(agg_y_hat_batch, np.mean(y_hat_t))

        agg_y_hat_batch = agg_y_hat_batch.reshape(len(agg_y_hat_batch), 1)
        self.y_hat = np.append(self.y_hat, agg_y_hat_batch)

    def batch_predict(self, channel):
        """
        Used trained LSTM model to predict test data arriving in batches.

        Args:
            channel (obj): Channel class object containing train/test data
                for X,y for a single channel

        Returns:
            channel (obj): Channel class object with y_hat values as attribute
        """

        num_batches = int((channel.y_test.shape[0] - self.config.l_s)
                          / self.config.batch_size)
        if num_batches < 0:
            raise ValueError('l_s ({}) too large for stream length {}.'
                             .format(self.config.l_s, channel.y_test.shape[0]))

        # each window is predicted independently, so predict them all in one
        # call (avoids hundreds of small predict calls and tf.function
        # retracing) and then aggregate batch by batch as data would arrive
        y_hat_all = self.model.predict(channel.X_test,
                                       batch_size=self.config.batch_size,
                                       verbose=0)

        # simulate data arriving in batches, aggregate each batch
        for i in range(0, num_batches + 1):
            prior_idx = i * self.config.batch_size
            idx = (i + 1) * self.config.batch_size

            if i + 1 == num_batches + 1:
                # remaining values won't necessarily equal batch size
                idx = channel.y_test.shape[0]

            y_hat_batch = y_hat_all[prior_idx:idx]
            self.aggregate_predictions(y_hat_batch)

        self.y_hat = np.reshape(self.y_hat, (self.y_hat.size,))

        channel.y_hat = self.y_hat

        np.save(os.path.join('data', self.run_id, 'y_hat', '{}.npy'
                             .format(self.chan_id)), self.y_hat)

        return channel
