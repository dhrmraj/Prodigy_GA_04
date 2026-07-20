# 🖼️ Image-to-Image Translation with Pix2Pix
### Prodigy InfoTech - Generative AI Internship : Task 4

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)

> An advanced conditional Generative Adversarial Network (cGAN) implementation that translates structural image layouts (like building facades) into photorealistic images using the **Pix2Pix** architecture.

---

## 📖 Overview

This project was developed as **Task 4** for the **Generative AI Internship** at **Prodigy InfoTech**. 

It utilizes a powerful AI technique known as **Pix2Pix**, which trains two competing neural networks: a **Generator** (to synthesize images) and a **Discriminator** (to distinguish real photos from fakes). By employing a U-Net based architecture with skip connections, the model preserves high-level structural integrity while generating highly detailed photorealistic textures.

---

## ✨ Core Technology

- **U-Net Generator:** Bypasses informational bottlenecks using skip connections to retain fine spatial details.
- **Conditional Generation:** Unlike standard GANs that generate random images, this model maps specifically from an input condition (e.g., a colored layout mask) to a target domain.
- **Dynamic Weight Retrieval:** Automatically handles the fetching and caching of pre-trained model weights on the first run.

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.7+
- PyTorch & TorchVision installed

### Setup Instructions

1. **Clone the repository:**
    git clone https://github.com/dhrmraj/Prodigy_GA_04.git
    cd Prodigy_GA_04

2. **Install dependencies:**
    pip install torch torchvision pillow

### Running the Inference

To generate a translated image, run the script from your terminal:

    python pix2pix_model.py

- By default, it will look for an `input.png` file. You can also specify a custom path using `--source your_image.png`.
- The synthesized photorealistic image will be automatically saved as `result.png`.

*Note: The script automatically downloads the `facades_label2photo.pth` weights upon initial execution.*

---

## 👨‍💻 Author

**Bijendra Singh Shekhawat**  
- GitHub: [@dhrmraj](https://github.com/dhrmraj)
- Role: Generative AI Intern @ Prodigy InfoTech

---

## 📄 License
This project is open-source and available under the **MIT License**.