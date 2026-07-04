"""
model_keras.py  —  PicoSAM3 in TensorFlow/Keras
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def depthwise_block(x, out_channels, name_prefix):
    x = layers.DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False, name=f'{name_prefix}_dw')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_dw_bn')(x)
    x = layers.ReLU(name=f'{name_prefix}_dw_relu')(x)
    x = layers.Conv2D(out_channels, kernel_size=1, use_bias=False, name=f'{name_prefix}_pw')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_pw_bn')(x)
    x = layers.ReLU(name=f'{name_prefix}_pw_relu')(x)
    return x

def eca_block(x, name_prefix):
    channels = x.shape[-1]
    # Use reduce_mean instead of GlobalAveragePooling2D to avoid TILE op
    y = layers.GlobalAveragePooling2D(name=f'{name_prefix}_gap')(x)
    y = layers.Reshape((1, 1, int(channels)), name=f'{name_prefix}_reshape')(y)
    y = layers.Conv2D(channels, kernel_size=1, use_bias=False, name=f'{name_prefix}_conv')(y)
    y = layers.Activation('sigmoid', name=f'{name_prefix}_sigmoid')(y)
    return layers.Multiply(name=f'{name_prefix}_mul')([x, y])


def build_picosam3(input_shape=(96, 96, 3), channels=None):
    
    if channels is None:
        channels = [48, 96, 160, 256]
    c1, c2, c3, c4 = channels
    c_btn  = int(c4 * 1.25)
    c_dec1 = int(c4 * 0.75)
    c_dec2 = int(c4 * 0.5)
    c_dec3 = int(c4 * 0.3125)
    c_dec4 = int(c4 * 0.15625)

    inputs = keras.Input(shape=(96, 96, 3), batch_size=1, name='input')

    # Encoder
    # f1 = depthwise_block(inputs, 48, 'enc1')
    # d1 = layers.Conv2D(48, 3, strides=2, padding='same', use_bias=False, name='down1')(f1)

    # f2 = depthwise_block(d1, 96, 'enc2')
    # d2 = layers.Conv2D(96, 3, strides=2, padding='same', use_bias=False, name='down2')(f2)

    # f3 = depthwise_block(d2, 160, 'enc3')
    # d3 = layers.Conv2D(160, 3, strides=2, padding='same', use_bias=False, name='down3')(f3)

    # f4 = depthwise_block(d3, 256, 'enc4')
    # d4 = layers.Conv2D(256, 3, strides=2, padding='same', use_bias=False, name='down4')(f4)
    f1 = depthwise_block(inputs, c1, 'enc1')
    d1 = layers.Conv2D(c1, 3, strides=2, padding='same', use_bias=False, name='down1')(f1)

    f2 = depthwise_block(d1, c2, 'enc2')
    d2 = layers.Conv2D(c2, 3, strides=2, padding='same', use_bias=False, name='down2')(f2)

    f3 = depthwise_block(d2, c3, 'enc3')
    d3 = layers.Conv2D(c3, 3, strides=2, padding='same', use_bias=False, name='down3')(f3)

    f4 = depthwise_block(d3, c4, 'enc4')
    d4 = layers.Conv2D(c4, 3, strides=2, padding='same', use_bias=False, name='down4')(f4)

    # Bottleneck (dilated conv replaced with regular depthwise for Coral compatibility)
    b = depthwise_block(d4, c_btn, 'btn1')
    b = depthwise_block(b, c_btn, 'btn2')

    # Decoder

    u1 = layers.UpSampling2D(size=2, interpolation='nearest', name='up1')(b)
    u1 = depthwise_block(u1, c_dec1, 'dec1')
    u1 = layers.Add(name='add1')([u1, layers.Conv2D(c_dec1, 1, use_bias=True, name='skip4')(f4)])

    u2 = layers.UpSampling2D(size=2, interpolation='nearest', name='up2')(u1)
    u2 = depthwise_block(u2, c_dec2, 'dec2')
    u2 = layers.Add(name='add2')([u2, layers.Conv2D(c_dec2, 1, use_bias=True, name='skip3')(f3)])

    u3 = layers.UpSampling2D(size=2, interpolation='nearest', name='up3')(u2)
    u3 = depthwise_block(u3, c_dec3, 'dec3')
    u3 = layers.Add(name='add3')([u3, layers.Conv2D(c_dec3, 1, use_bias=True, name='skip2')(f2)])

    u4 = layers.UpSampling2D(size=2, interpolation='nearest', name='up4')(u3)
    u4 = depthwise_block(u4, c_dec4, 'dec4')
    u4 = layers.Add(name='add4')([u4, layers.Conv2D(c_dec4, 1, use_bias=True, name='skip1')(f1)])

    # ECA + Refine
    # u4 = eca_block(u4, 'eca')
    u4 = layers.DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False, name='refine_dw')(u4)
    u4 = layers.BatchNormalization(name='refine_bn')(u4)
    u4 = layers.ReLU(name='refine_relu')(u4)
    outputs = layers.Conv2D(1, kernel_size=1, name='output_logit')(u4)

    return keras.Model(inputs=inputs, outputs=outputs, name='PicoSAM3')

model = build_picosam3()
print(f"Total parameters: {model.count_params()/1e6:.3f}M")

def build_picosam3_narrow():
    model = build_picosam3(channels=[32, 64, 128, 192])
    print(f"Total parameters: {model.count_params()/1e6:.3f}M")
    return model

def build_picosam3_wide():
    model = build_picosam3(channels=[64, 128, 192, 320])
    print(f"Total parameters: {model.count_params()/1e6:.3f}M")
    return model

