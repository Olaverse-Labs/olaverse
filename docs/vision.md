# Vision

Prism is a set of small image-to-image models: upscaling, denoising, and hiding a short message in an image. They run on modest hardware.

Install with `pip install olaverse[vision]`.

!!! note "Downloaded code"
    Each Prism model's architecture is a `model.py` file in its Hugging Face repo. Loading a Prism model downloads and runs that file. All Prism repos are published by Olaverse under Apache-2.0.

---

## Upscaling

```python
from olaverse import PrismUpscaler

PrismUpscaler(size="2x").upscale("input.jpg").save("output.jpg")
PrismUpscaler(size="max").upscale("input.jpg", target_size=(1024, 1024)).save("output.jpg")
```

| `size=` | Model | Scale | Use when |
|---|---|---|---|
| `"2x"` (default) | FSRCNN, ~25K parameters | 2x | Speed matters |
| `"4x"` | FSRCNN, ~25K parameters | 4x | You need a bigger jump and can accept some smoothing |
| `"max"` | LIIF | Any size | You need an exact output size |

All three were trained on realistically degraded images (blur, sensor noise, JPEG compression), not just downscaled ones.

**Limits.** `4x` over-smooths fine texture such as hair. None of the three have been tested on standard academic benchmarks; the model cards compare them informally with bicubic upscaling.

---

## Denoising

Removes noise, blur and JPEG artefacts.

```python
from olaverse import PrismDenoiser

PrismDenoiser().denoise("noisy.jpg").save("denoised.jpg")
```

**Limits.**

- Output is always 128×128 pixels, whatever the input size. Split large images into tiles, or upscale afterwards with `PrismUpscaler(size="max")`.
- It reduces noise (+3 to 4 dB PSNR on complex scenes) but rarely removes all of it.
- Nearly grey images can come back with a faint colour tint.

---

## Steganography

Hides a message of up to 8 ASCII characters (64 bits) in an image, invisibly, and reads it back.

```python
from olaverse import PrismSteganography

steg = PrismSteganography()
image = steg.hide("cover.jpg", "hi there")
image.save("stego.png")          # must be PNG
steg.reveal(image)               # → 'hi there'
```

!!! warning "Save as PNG"
    The message doesn't survive JPEG at any quality, including 100, or resizing. It survives PNG and mild noise. There's no error correction; add your own redundancy if you need near-perfect recovery.

Images are resized to 128×128. Longer messages are cut to 8 bytes, which can split a non-ASCII character.

---

Full parameter lists: [API reference → Vision](reference.md#vision). Model cards: [prism-upscaler-2x](https://huggingface.co/olaverse/prism-upscaler-2x) · [prism-upscaler-4x](https://huggingface.co/olaverse/prism-upscaler-4x) · [prism-upscaler-max](https://huggingface.co/olaverse/prism-upscaler-max) · [prism-denoiser](https://huggingface.co/olaverse/prism-denoiser) · [prism-steganography](https://huggingface.co/olaverse/prism-steganography).
