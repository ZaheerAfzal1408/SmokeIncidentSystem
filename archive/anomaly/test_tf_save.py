import tensorflow as tf
from tensorflow.keras.layers import Dense, Input

inputs = Input(shape=(4,))
outputs = Dense(4)(inputs)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())
model.save('model.h5')
print("Saved model.h5 successfully.")
