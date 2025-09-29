"""
Stability AI의 sd-vae-ft-ema 체크포인트를 사용하여 
latent space에서 랜덤 샘플링하고 이미지를 생성하는 코드
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from diffusers import AutoencoderKL
import os
from datetime import datetime

class VAEImageGenerator:
    def __init__(self, model_name="stabilityai/sd-vae-ft-ema"):
        """
        VAE 모델을 초기화합니다.
        
        Args:
            model_name (str): 사용할 VAE 모델 이름
        """
        # Apple Silicon Mac에서는 MPS, NVIDIA GPU에서는 CUDA, 그 외에는 CPU 사용
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print(f"사용 중인 디바이스: {self.device} (Apple Silicon GPU)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"사용 중인 디바이스: {self.device} (NVIDIA GPU)")
        else:
            self.device = torch.device("cpu")
            print(f"사용 중인 디바이스: {self.device}")
        
        # VAE 모델 로드
        print(f"{model_name} 모델을 로드하는 중...")
        self.vae = AutoencoderKL.from_pretrained(model_name)
        self.vae.to(self.device)
        
        # MPS에서 데이터 타입 통일
        if self.device.type == "mps":
            self.vae = self.vae.to(dtype=torch.float32)
        elif self.device.type == "cuda":
            self.vae = self.vae.to(dtype=torch.float16)
            
        self.vae.eval()
        
        # latent space 차원 정보
        self.latent_channels = self.vae.config.latent_channels
        print(f"Latent channels: {self.latent_channels}")
        
    def sample_from_latent_space(self, batch_size=1, height=64, width=64):
        """
        latent space에서 랜덤하게 샘플링합니다.
        
        Args:
            batch_size (int): 생성할 이미지 수
            height (int): latent space의 높이 (실제 이미지는 8배 크기)
            width (int): latent space의 너비 (실제 이미지는 8배 크기)
            
        Returns:
            torch.Tensor: 랜덤 샘플링된 latent 벡터
        """
        # 표준 정규분포에서 랜덤 샘플링
        latent_sample = torch.randn(
            batch_size, 
            self.latent_channels, 
            height, 
            width,
            device=self.device,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32
        )
        
        # VAE의 스케일링 팩터 적용 (일반적으로 0.18215)
        scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.18215)
        latent_sample = latent_sample / scaling_factor
        
        return latent_sample
    
    def decode_latent_to_image(self, latent_sample):
        """
        latent 벡터를 이미지로 디코딩합니다.
        
        Args:
            latent_sample (torch.Tensor): latent 벡터
            
        Returns:
            PIL.Image: 생성된 이미지
        """
        with torch.no_grad():
            # VAE 디코더를 통해 이미지 생성
            # vae.decode()는 DecoderOutput 객체를 반환하고, .sample이 실제 디코딩된 이미지 텐서
            decoded = self.vae.decode(latent_sample).sample
            
            # [-1, 1] 범위를 [0, 1]로 변환
            decoded = (decoded + 1.0) / 2.0
            
            # [0, 1] 범위를 [0, 255]로 변환하고 uint8로 변환
            decoded = torch.clamp(decoded, 0.0, 1.0)
            decoded = (decoded * 255).cpu().numpy().astype(np.uint8)
            
            # (batch, channels, height, width) -> (batch, height, width, channels)
            decoded = decoded.transpose(0, 2, 3, 1)
            
            return decoded
    
    def generate_images(self, num_images=4, latent_size=(64, 64), save_images=True):
        """
        여러 이미지를 생성하고 표시/저장합니다.
        
        Args:
            num_images (int): 생성할 이미지 수
            latent_size (tuple): latent space 크기 (height, width)
            save_images (bool): 이미지 저장 여부
        """
        print(f"{num_images}개의 이미지를 생성하는 중...")
        
        # latent space에서 샘플링
        latent_samples = self.sample_from_latent_space(
            batch_size=num_images,
            height=latent_size[0],
            width=latent_size[1]
        )
        
        # 디코딩
        decoded_images = self.decode_latent_to_image(latent_samples)
        
        # 이미지 표시
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()
        
        for i in range(min(num_images, 4)):
            axes[i].imshow(decoded_images[i])
            axes[i].set_title(f'생성된 이미지 {i+1}')
            axes[i].axis('off')
        
        # 빈 subplot 제거
        for i in range(num_images, 4):
            axes[i].remove()
        
        plt.tight_layout()
        plt.show()
        
        # 이미지 저장
        if save_images:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = f"generated_images_{timestamp}"
            os.makedirs(save_dir, exist_ok=True)
            
            for i in range(num_images):
                image = Image.fromarray(decoded_images[i])
                image.save(os.path.join(save_dir, f"vae_generated_{i+1}.png"))
            
            print(f"이미지가 '{save_dir}' 폴더에 저장되었습니다.")
        
        return decoded_images
    
    def generate_with_different_scales(self, num_samples=3):
        """
        다양한 스케일로 이미지를 생성하여 비교합니다.
        """
        scales = [0.5, 1.0, 1.5]
        fig, axes = plt.subplots(len(scales), num_samples, figsize=(15, 10))
        
        for scale_idx, scale in enumerate(scales):
            print(f"스케일 {scale}로 이미지 생성 중...")
            
            # latent 샘플링
            latent_sample = self.sample_from_latent_space(
                batch_size=num_samples,
                height=64,
                width=64
            )
            
            # 스케일 적용
            scaled_latent = latent_sample * scale
            
            # 디코딩
            decoded_images = self.decode_latent_to_image(scaled_latent)
            
            for img_idx in range(num_samples):
                axes[scale_idx, img_idx].imshow(decoded_images[img_idx])
                axes[scale_idx, img_idx].set_title(f'Scale {scale}')
                axes[scale_idx, img_idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"different_scales_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.show()

def main():
    """메인 실행 함수"""
    print("=== VAE 이미지 생성기 시작 ===")
    
    try:
        # VAE 생성기 초기화
        generator = VAEImageGenerator()
        
        print("\n1. 기본 이미지 생성 (4개)")
        generator.generate_images(num_images=4)
        
        print("\n2. 다양한 스케일로 이미지 생성")
        generator.generate_with_different_scales(num_samples=3)
        
        print("\n3. 더 큰 해상도로 이미지 생성")
        generator.generate_images(
            num_images=2, 
            latent_size=(96, 96),  # 768x768 이미지 생성
            save_images=True
        )
        
    except Exception as e:
        print(f"오류 발생: {e}")
        print("GPU가 사용 가능한지, 그리고 필요한 패키지가 설치되어 있는지 확인해주세요.")
        print("Mac의 경우 MPS, NVIDIA GPU의 경우 CUDA가 자동으로 감지됩니다.")

if __name__ == "__main__":
    main()
