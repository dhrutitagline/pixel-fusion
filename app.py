import gradio as gr
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
import numpy as np
import cv2
import os

# Load TF Hub model
model = hub.load("https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2")

# Create output directory
os.makedirs("results", exist_ok=True)
counter_file = "results/counter.txt"

# Initialize or load image counter
if not os.path.exists(counter_file):
    with open(counter_file, "w") as f:
        f.write("1")

with open(counter_file, "r") as f:
    counter = int(f.read().strip())

def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.0, threshold=0): 
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    sharpened = float(amount + 1) * image - float(amount) * blurred
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    if threshold > 0:
        low_contrast_mask = np.absolute(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    return sharpened

def style_transfer(content_img, style_img, style_weight=1, content_weight=1, style_blur=False):
    global counter

    content_img_np = np.array(content_img)
    style_img_np = np.array(style_img)

    print("📥 Content image shape (input):", content_img_np.shape)
    print("🎨 Style image shape (input):", style_img_np.shape)

    # Save content and style images
    content_path = f"results/content_{counter:03d}.jpg"
    style_path = f"results/style_{counter:03d}.jpg"
    output_path = f"results/output_{counter:03d}.jpg"

    Image.fromarray(content_img_np).save(content_path)
    Image.fromarray(style_img_np).save(style_path)

    # Sharpen the content image
    content_img_np = unsharp_mask(content_img_np, amount=1)

    model_input_size = (1024, 1024)
    content_tensor = tf.image.resize(
        tf.convert_to_tensor(content_img_np, dtype=tf.float32)[tf.newaxis, ...] / 255.,
        model_input_size,
        preserve_aspect_ratio=True
    )
    style_tensor = tf.convert_to_tensor(style_img_np, dtype=tf.float32)[tf.newaxis, ...] / 255.

    if style_blur:
        style_tensor = tf.nn.avg_pool(style_tensor, ksize=[3, 3], strides=[1, 1], padding="VALID")

    style_tensor = tf.image.adjust_contrast(style_tensor, style_weight)
    content_tensor = tf.image.adjust_contrast(content_tensor, content_weight)
    content_tensor = tf.image.adjust_saturation(content_tensor, 2)
    content_tensor = tf.image.adjust_contrast(content_tensor, 1.5)

    # Apply style transfer
    stylized = model(content_tensor, style_tensor)[0]
    stylized_np = np.squeeze(stylized.numpy(), axis=0)
    stylized_np = (stylized_np * 255).astype(np.uint8)

    # Resize back to original content size
    stylized_resized = cv2.resize(
        stylized_np,
        (content_img_np.shape[1], content_img_np.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    # Final sharpening
    stylized_resized = unsharp_mask(stylized_resized, amount=1.0)

    # Save output image
    Image.fromarray(stylized_resized).save(output_path)

    # Update and store the counter
    counter += 1
    with open(counter_file, "w") as f:
        f.write(str(counter))

    print("📤 Stylized image shape (output):", stylized_resized.shape)
    return Image.fromarray(stylized_resized)

# Interface metadata
title = "PixelFusion🧬"
description = "Gradio Demo for Artistic Neural Style Transfer. Upload a content image and a style image. [Learn More](https://www.tensorflow.org/tutorials/generative/style_transfer)."
article = "<p style='text-align: center'><a href='https://github.com/0xsynapse' target='_blank'>GitHub</a></p>"

interface = gr.Interface(
    fn=style_transfer,
    inputs=[
        gr.Image(label="Upload Content Image"),
        gr.Image(label="Upload Style Image")
    ],
    outputs=gr.Image(type="pil"),
    title=title,
    description=description,
    article=article
)

interface.launch(debug=True,share=True)
