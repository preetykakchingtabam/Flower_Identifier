# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
# import os

# # Paths
# data_dir = "data/flowers"
# model_path = "model/flower_model.h5"

# # Parameters
# img_height, img_width = 180, 180
# batch_size = 32

# # Data Preprocessing
# datagen = ImageDataGenerator(
#     rescale=1./255,
#     validation_split=0.2
# )

# train_data = datagen.flow_from_directory(
#     data_dir,
#     target_size=(img_height, img_width),
#     batch_size=batch_size,
#     subset="training"
# )

# val_data = datagen.flow_from_directory(
#     data_dir,
#     target_size=(img_height, img_width),
#     batch_size=batch_size,
#     subset="validation"
# )

# # Model
# model = Sequential([
#     Conv2D(32, (3,3), activation='relu', input_shape=(img_height, img_width, 3)),
#     MaxPooling2D(2,2),
    
#     Conv2D(64, (3,3), activation='relu'),
#     MaxPooling2D(2,2),
    
#     Flatten(),
#     Dense(128, activation='relu'),
#     Dropout(0.5),
#     Dense(train_data.num_classes, activation='softmax')
# ])

# model.compile(optimizer='adam',
#               loss='categorical_crossentropy',
#               metrics=['accuracy'])

# # Training
# es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
# mc = ModelCheckpoint(model_path, save_best_only=True)

# history = model.fit(
#     train_data,
#     validation_data=val_data,
#     epochs=10,
#     callbacks=[es, mc]
# )

# print("✅ Model trained and saved at", model_path)


import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# 1. Update Path to point to your new folder structure
data_dir = "data/train"  
model_path = "model/flower_model.h5"

# Parameters
img_height, img_width = 180, 180
batch_size = 32

# 2. Data Preprocessing WITH AUGMENTATION
# This helps the model recognize patterns (like rose petals) regardless of orientation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,      # Rotates images randomly up to 30 degrees
    width_shift_range=0.2,  # Shifts images horizontally
    height_shift_range=0.2, # Shifts images vertically
    shear_range=0.2,        # Distorts image along an axis
    zoom_range=0.2,         # Randomly zooms in/out
    horizontal_flip=True,   # Flips images (roses look the same flipped!)
    fill_mode='nearest'
)

train_data = datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    subset="training"
)

# Note: We don't usually augment validation data, just rescale it
val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_data = val_datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    subset="validation"
)

# 3. Enhanced Model Structure
# Added an extra layer and adjusted units for better pattern recognition
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(img_height, img_width, 3)),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'), # Added this layer for more complex features
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(256, activation='relu'),         # Increased from 128 to 256
    Dropout(0.5),
    Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 4. Training with more Patience
# Increased epochs and patience so the model has time to learn the augmented data
es = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
mc = ModelCheckpoint(model_path, save_best_only=True)

print("🚀 Starting training with augmentation...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=50, # Increased from 10; EarlyStopping will stop it if it finishes early
    callbacks=[es, mc]
)

print("✅ Model trained with improvements and saved at", model_path)