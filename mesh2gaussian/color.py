"""NumPy sRGB transfer functions for texture sampling."""
import numpy as np

def srgb_to_linear(values):
    return np.where(values<=.04045,values/12.92,((values+.055)/1.055).clip(0)**2.4)


def linear_to_srgb(values):
    return np.where(values<=.0031308,values*12.92,1.055*values.clip(.0031308, None)**(1/2.4)-.055)


def linear_texture(texture):
    image = np.asarray(texture, np.float32) / 255
    return np.where(image <= .04045, image / 12.92, ((image + .055) / 1.055) ** 2.4)
