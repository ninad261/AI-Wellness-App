import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# Configuration
IMG_SIZE = 48
BATCH_SIZE = 64
INITIAL_EPOCHS = 15  # Epochs already completed
TOTAL_EPOCHS = 35  # Total target epochs
LEARNING_RATE = 0.0001  # Lower learning rate for fine-tuning

# Emotion labels
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Paths - Updated to match your directory structure
TRAIN_DIR = 'fer2013/train'
TEST_DIR = 'fer2013/test'
EXISTING_MODEL = 'final_emotion_model.h5'  # Your 15-epoch model

print("="*60)
print("RESUMING TRAINING FROM EPOCH 15 TO EPOCH 35")
print("="*60)

# Check if model exists
if not os.path.exists(EXISTING_MODEL):
    print(f"ERROR: Model file '{EXISTING_MODEL}' not found!")
    print("\nLooking for model files in current directory...")
    model_files = [f for f in os.listdir('.') if f.endswith('.h5')]
    if model_files:
        print(f"Found these .h5 files: {model_files}")
        print(f"\nPlease rename your trained model to '{EXISTING_MODEL}'")
        print(f"Or update EXISTING_MODEL variable in the script.")
    else:
        print("No .h5 model files found!")
    exit(1)

# Check if dataset exists
if not os.path.exists(TRAIN_DIR):
    print(f"ERROR: Training directory '{TRAIN_DIR}' not found!")
    print("Please ensure fer2013 dataset is in the current directory.")
    exit(1)

# Load the existing model
print(f"\nLoading model from {EXISTING_MODEL}...")
model = keras.models.load_model(EXISTING_MODEL)
print("Model loaded successfully!")

# Display model summary
print("\nModel Architecture:")
model.summary()

# Recompile with lower learning rate for fine-tuning
print(f"\nRecompiling model with learning rate: {LEARNING_RATE}")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Data augmentation (same as original training)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    shear_range=0.2,
    fill_mode='nearest',
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Load training data
print("\nLoading training data...")
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='grayscale',
    subset='training',
    shuffle=True
)

# Load validation data
validation_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='grayscale',
    subset='validation',
    shuffle=True
)

# Load test data
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='grayscale',
    shuffle=False
)

print(f"\nDataset Statistics:")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {validation_generator.samples}")
print(f"Test samples: {test_generator.samples}")
print(f"Class indices: {train_generator.class_indices}")

# Callbacks
checkpoint = ModelCheckpoint(
    'best_emotion_model_epoch35.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

callbacks = [checkpoint, early_stopping, reduce_lr]

# Resume training
print("\n" + "="*60)
print(f"RESUMING TRAINING FROM EPOCH {INITIAL_EPOCHS + 1} TO {TOTAL_EPOCHS}")
print("="*60 + "\n")

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=TOTAL_EPOCHS,
    initial_epoch=INITIAL_EPOCHS,  # Start from epoch 15
    callbacks=callbacks,
    verbose=1
)

# Save final model
print("\nSaving final model...")
model.save('final_emotion_model_epoch35.h5')
print("Final model saved as 'final_emotion_model_epoch35.h5'")

# Evaluate on test set
print("\n" + "="*60)
print("EVALUATING ON TEST SET")
print("="*60)
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Plot training history
plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
epochs_range = range(INITIAL_EPOCHS + 1, INITIAL_EPOCHS + 1 + len(history.history['accuracy']))
plt.plot(epochs_range, history.history['accuracy'], label='Train Accuracy', linewidth=2)
plt.plot(epochs_range, history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
plt.title('Model Accuracy (Epochs 16-35)', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(epochs_range, history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(epochs_range, history.history['val_loss'], label='Val Loss', linewidth=2)
plt.title('Model Loss (Epochs 16-35)', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history_resumed.png', dpi=300)
print("\nTraining history plot saved as 'training_history_resumed.png'")

# Save training history
np.save('training_history_resumed.npy', history.history)
print("Training history data saved as 'training_history_resumed.npy'")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"\nGenerated Files:")
print(f"  1. best_emotion_model_epoch35.h5 (best model)")
print(f"  2. final_emotion_model_epoch35.h5 (final model)")
print(f"  3. training_history_resumed.png (plots)")
print(f"  4. training_history_resumed.npy (data)")
print(f"\nTo use in your backend:")
print(f"  Copy 'best_emotion_model_epoch35.h5' to:")
print(f"  '../AI-Wellness-App/backend/best_emotion_model.h5'")
print("="*60)