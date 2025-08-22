#!/usr/bin/env python3
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# EarlyStopping and checkpoints #* 8-22-25
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

train_dir = 'C:/Users/seana/OneDrive/Documents/tone_detection/dataset/train'
validation_data_dir = 'C:/Users/seana/OneDrive/Documents/tone_detection/dataset/valid'


# print(train_dataset.class_names)


model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu',
                           input_shape=(128, 128, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.BatchNormalization(momentum=0.9),

    tf.keras.layers.Conv2D(16, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(1024, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(8, activation='softmax')
])
# model.summary()


datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,  # added height shift for more agumentation #* 8-22-25
    rotation_range=15,  # added rotation for more agumentation #* 8-22-25
    zoom_range=0.1
)

train_gen = datagen.flow_from_directory(
    'dataset/train',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    'dataset/train',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)


model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30)

# Callbacks for early stopping and saving the best model #* 8-22-25
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint('emotion_cnn.h5', save_best_only=True)
]


model.save('emotion_cnn.h5')
