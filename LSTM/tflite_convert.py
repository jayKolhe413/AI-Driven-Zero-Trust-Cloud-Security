import tensorflow as tf

# Load your existing model
model = tf.keras.models.load_model('models/model_c/model_c_final.keras', compile=False)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
# Optimize for size/speed
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save it
with open('models/model_c/model_c_final.tflite', 'wb') as f:
    f.write(tflite_model)
print("Conversion complete: model_c_final.tflite created.")
