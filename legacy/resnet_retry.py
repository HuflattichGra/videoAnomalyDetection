import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report


def set_gpu_device():
    """
    Configure TensorFlow to use the first GPU with memory growth enabled
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.set_visible_devices(gpus[0], 'GPU')
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print(f"Using GPU: {gpus[0]}")
        except RuntimeError as e:
            print(e)
    else:
        print("No GPU found. Using CPU.")


def preprocess_and_augment_dataset(extract_dir, target_size=(224, 224), batch_size=128):
    """
    Preprocess and augment dataset with optimized parameters
    """
    datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=10,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = datagen.flow_from_directory(
        extract_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    validation_generator = datagen.flow_from_directory(
        extract_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    print("\n--- Dataset Information ---")
    print(f"Total Classes: {len(train_generator.class_indices)}")
    print("Class Labels:", train_generator.class_indices)

    return train_generator, validation_generator


def create_resnet_model(input_shape, num_classes):
    """
    Create a ResNet model with transfer learning and mixed precision
    """
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = True
    for layer in base_model.layers[:-30]:  # Freeze all but the last 30 layers
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = Model(inputs=base_model.input, outputs=output)

    # Learning rate scheduler
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=1e-4,
        decay_steps=10000,
        decay_rate=0.96,
        staircase=True
    )

    model.compile(
        optimizer=Adam(learning_rate=lr_schedule),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_model(model, train_generator, validation_generator, epochs=20):
    """
    Train the model with optimized callbacks
    """
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    )

    model_checkpoint = ModelCheckpoint(
        'best_resnet_model.keras',
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1
    )

    lr_reducer = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    csv_logger = CSVLogger('training_log.csv', append=True)

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=[early_stopping, model_checkpoint, lr_reducer, csv_logger],
        verbose=2,
        workers=1,  # 使用单线程防止多线程问题
        use_multiprocessing=False  # 禁用多进程
    )

    return history


def evaluate_model(model, validation_generator):
    """
    Evaluate model and print detailed classification report
    """
    evaluation = model.evaluate(validation_generator)
    print("\nModel Evaluation:")
    print(f"Test Loss: {evaluation[0]:.4f}")
    print(f"Test Accuracy: {evaluation[1]:.4f}")

    y_pred = model.predict(validation_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = validation_generator.classes

    class_names = list(validation_generator.class_indices.keys())

    print("\nDetailed Classification Report:")
    print(classification_report(
        y_true,
        y_pred_classes,
        target_names=class_names
    ))


def main():
    # Configure GPU
    set_gpu_device()

    # Path to dataset
    extract_dir = 'D:/stevens/595/Train'

    # Preprocess and augment dataset
    train_generator, validation_generator = preprocess_and_augment_dataset(extract_dir)

    # Create and compile model
    input_shape = (224, 224, 3)
    num_classes = len(train_generator.class_indices)
    resnet_model = create_resnet_model(input_shape, num_classes)

    # Print model summary
    resnet_model.summary()

    # Train the model
    history = train_model(resnet_model, train_generator, validation_generator, epochs=20)

    # Evaluate the model
    evaluate_model(resnet_model, validation_generator)


if __name__ == '__main__':
    main()
