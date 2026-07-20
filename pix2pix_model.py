import torch
import torch.nn as nn
import argparse
import os
import urllib.request
from PIL import Image
import torchvision.transforms as img_transforms
import torchvision.utils as vis_utils
import functools

class Pix2PixNode(nn.Module):
    def __init__(self, channels_out, channels_in, input_channels=None,
                 inner_module=None, is_outer=False, is_inner=False, norm_type=nn.BatchNorm2d, apply_dropout=False):
        super(Pix2PixNode, self).__init__()
        self.is_outer = is_outer
        
        if type(norm_type) == functools.partial:
            use_bias = norm_type.func == nn.InstanceNorm2d
        else:
            use_bias = norm_type == nn.InstanceNorm2d
            
        if input_channels is None:
            input_channels = channels_out
            
        conv_down = nn.Conv2d(input_channels, channels_in, kernel_size=4, stride=2, padding=1, bias=use_bias)
        relu_down = nn.LeakyReLU(0.2, True)
        relu_up = nn.ReLU(True)

        if is_outer:
            conv_up = nn.ConvTranspose2d(channels_in * 2, channels_out, kernel_size=4, stride=2, padding=1)
            layers_down = [conv_down]
            layers_up = [relu_up, conv_up, nn.Tanh()]
            network = layers_down + [inner_module] + layers_up
        elif is_inner:
            conv_up = nn.ConvTranspose2d(channels_in, channels_out, kernel_size=4, stride=2, padding=1, bias=use_bias)
            layers_down = [relu_down, conv_down]
            layers_up = [relu_up, conv_up, norm_type(channels_out)]
            network = layers_down + layers_up
        else:
            conv_up = nn.ConvTranspose2d(channels_in * 2, channels_out, kernel_size=4, stride=2, padding=1, bias=use_bias)
            layers_down = [relu_down, conv_down, norm_type(channels_in)]
            layers_up = [relu_up, conv_up, norm_type(channels_out)]

            if apply_dropout:
                network = layers_down + [inner_module] + layers_up + [nn.Dropout(0.5)]
            else:
                network = layers_down + [inner_module] + layers_up

        self.network = nn.Sequential(*network)

    def forward(self, data):
        if self.is_outer:
            return self.network(data)
        else:
            return torch.cat([data, self.network(data)], 1)

class ImageTranslationUNet(nn.Module):
    def __init__(self, in_c=3, out_c=3, down_steps=8, filters=64, norm_type=nn.BatchNorm2d, drop=True):
        super(ImageTranslationUNet, self).__init__()
        
        node = Pix2PixNode(filters * 8, filters * 8, input_channels=None, inner_module=None, norm_type=norm_type, is_inner=True)
        for _ in range(down_steps - 5):
            node = Pix2PixNode(filters * 8, filters * 8, input_channels=None, inner_module=node, norm_type=norm_type, apply_dropout=drop)
            
        node = Pix2PixNode(filters * 4, filters * 8, input_channels=None, inner_module=node, norm_type=norm_type)
        node = Pix2PixNode(filters * 2, filters * 4, input_channels=None, inner_module=node, norm_type=norm_type)
        node = Pix2PixNode(filters, filters * 2, input_channels=None, inner_module=node, norm_type=norm_type)
        
        self.network = Pix2PixNode(out_c, filters, input_channels=in_c, inner_module=node, is_outer=True, norm_type=norm_type)

    def forward(self, img_input):
        return self.network(img_input)

def fetch_model_weights(dest_path):
    source_url = "http://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth"
    print(f"[FETCH] Downloading weights from {source_url}...")
    urllib.request.urlretrieve(source_url, dest_path)
    print(f"[SUCCESS] Weights saved at {dest_path}")

def generate_placeholder(filepath):
    print(f"[WARN] Input not found. Generating placeholder at {filepath}.")
    placeholder = Image.new('RGB', (256, 256), color=(255, 0, 0))
    placeholder.save(filepath)

def execute_translation():
    parser = argparse.ArgumentParser(description="AI Image Translation via Pix2Pix")
    parser.add_argument("--source", type=str, default="input.png", help="Path to source image")
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        generate_placeholder(args.source)
        
    source_image = Image.open(args.source).convert("RGB")
    
    preprocess = img_transforms.Compose([
        img_transforms.Resize((256, 256)),
        img_transforms.ToTensor(),
        img_transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    tensor_data = preprocess(source_image).unsqueeze(0)
    compute_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Computing on: {compute_device}")
    
    cgan_model = ImageTranslationUNet(in_c=3, out_c=3, down_steps=8, norm_type=nn.BatchNorm2d, drop=True)
    weight_file = "facades_label2photo.pth"
    
    if not os.path.exists(weight_file):
        fetch_model_weights(weight_file)
        
    print(f"[INFO] Initializing model with {weight_file}")
    model_state = torch.load(weight_file, map_location=compute_device, weights_only=True)
    cgan_model.load_state_dict(model_state)
        
    cgan_model.to(compute_device)
    cgan_model.eval()
    tensor_data = tensor_data.to(compute_device)
    
    print("[INFO] Generating output...")
    with torch.no_grad():
        final_output = cgan_model(tensor_data)
        
    target_path = "result.png"
    vis_utils.save_image(final_output.data, target_path, normalize=True, value_range=(-1, 1))
    print(f"[SUCCESS] Image written to {target_path}")

if __name__ == "__main__":
    execute_translation()