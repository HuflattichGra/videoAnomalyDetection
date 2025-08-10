import os
import logging
from typing import Tuple, Dict, List, Optional

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report


# GPU Configuration and Optimization
def configure_gpu():
    """
    Configure GPU settings for TensorFlow.

    This function sets up GPU memory growth and provides logging about available devices.
    """
    # List available GPUs
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        try:
            # Enable memory growth to prevent TensorFlow from consuming all GPU memory
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

            logging.info(f"Found {len(gpus)} GPU(s). Using GPU for computation.")

            # Optional: Set visible devices if you want to use specific GPUs
            # tf.config.set_visible_devices(gpus[0], 'GPU')
        except RuntimeError as e:
            logging.error(f"GPU configuration error: {e}")
    else:
        logging.warning("No GPU found. Falling back to CPU.")


# Call GPU configuration at the start
configure_gpu()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImageClassificationPipeline:
    def __init__(
            self,
            dataset_dir: str,
            input_shape: Tuple[int, int, int] = (224, 224, 3),
            batch_size: int = 32,
            validation_split: float = 0.2,
            learning_rate: float = 0.0001,
            epochs: int = 20,
            mixed_precision: bool = True
    ):
        """
        Initialize the image classification pipeline with GPU-specific configurations.

        Args:
            mixed_precision (bool): Enable mixed precision training for GPU optimization
        """
        self.dataset_dir = dataset_dir
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.learning_rate = learning_rate
        self.epochs = epochs

        # GPU-specific configurations
        if mixed_precision:
            self._enable_mixed_precision()

        self.train_generator = None
        self.validation_generator = None
        self.model = None
        self.history = None

    def _enable_mixed_precision(self):
        """
        Enable mixed precision training for improved GPU performance.

        Mixed precision uses float16 for faster computation while maintaining float32 precision
        where necessary.
        """
        try:
            from tensorflow.keras import mixed_precision

            # Set global policy to mixed precision
            mixed_precision.set_global_policy('mixed_float16')
            logger.info("Mixed precision training enabled.")
        except Exception as e:
            logger.warning(f"Could not enable mixed precision: {e}")

    def preprocess_dataset(self) -> Tuple[ImageDataGenerator, ImageDataGenerator]:
        """
        Create data generators with preprocessing and augmentation.

        Uses GPU-friendly augmentation techniques.
        """
        # Use GPU-friendly augmentation
        datagen = ImageDataGenerator(
            rescale=1. / 255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            validation_split=self.validation_split
        )

        try:
            # Use GPU-optimized data loading
            self.train_generator = datagen.flow_from_directory(
                self.dataset_dir,
                target_size=self.input_shape[:2],
                batch_size=self.batch_size,
                class_mode='categorical',
                subset='training',
                shuffle=True
            )

            self.validation_generator = datagen.flow_from_directory(
                self.dataset_dir,
                target_size=self.input_shape[:2],
                batch_size=self.batch_size,
                class_mode='categorical',
                subset='validation',
                shuffle=False
            )
        except Exception as e:
            logger.error(f"Error processing dataset: {e}")
            raise

        self._log_dataset_info()
        return self.train_generator, self.validation_generator

    def create_model(self) -> Model:
        """
        Create a GPU-optimized ResNet50 transfer learning model.
        """
        # Use GPU strategy for model creation
        with tf.device('/GPU:0'):
            num_classes = len(self.train_generator.class_indices)

            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
            base_model.trainable = False

            x = base_model.output
            x = GlobalAveragePooling2D()(x)

            # Use mixed precision friendly layers
            x = Dense(1024, activation='relu', dtype='float32')(x)
            x = Dropout(0.5)(x)
            output = Dense(
                num_classes,
                activation='softmax',
                dtype='float32'  # Ensure final layer uses float32
            )(x)

            self.model = Model(inputs=base_model.input, outputs=output)

            # Use GPU-optimized optimizer
            optimizer = tf.keras.optimizers.experimental.Adam(
                learning_rate=self.learning_rate
            )

            self.model.compile(
                optimizer=optimizer,
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )

        return self.model

    def train(self) -> Dict:
        """
        Train the model with GPU-specific callbacks and strategies.
        """
        # Use GPU strategy for training
        strategy = tf.distribute.MirroredStrategy()

        with strategy.scope():
            # Recreate the model within the strategy scope
            self.create_model()

            # GPU-friendly callbacks
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            )

            model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
                'best_resnet_model.keras',
                save_best_only=True,
                monitor='val_accuracy'
            )

            # Tensorboard for monitoring GPU training
            tensorboard_callback = tf.keras.callbacks.TensorBoard(
                log_dir='./logs',
                histogram_freq=1,
                profile_batch=(10, 50)  # Profile performance
            )

            # Train with mixed precision and distributed strategy
            self.history = self.model.fit(
                self.train_generator,
                epochs=self.epochs,
                validation_data=self.validation_generator,
                callbacks=[
                    early_stopping,
                    model_checkpoint,
                    tensorboard_callback
                ]
            )

        return self.history.history


def main():
    """Main execution function with GPU optimization."""
    # Ensure GPU is configured
    configure_gpu()

    # Configuration
    dataset_dir = 'D:/stevens/595/Train'

    # Initialize and run pipeline
    pipeline = ImageClassificationPipeline(
        dataset_dir,
        batch_size=64,  # Increased batch size for GPU
        mixed_precision=True
    )

    # Preprocess dataset
    train_gen, val_gen = pipeline.preprocess_dataset()

    # Create and train model
    model = pipeline.create_model()
    training_history = pipeline.train()

    # Evaluate model
    evaluation_report = pipeline.evaluate()

    logger.info("Training completed successfully on GPU.")


if __name__ == '__main__':
    main()