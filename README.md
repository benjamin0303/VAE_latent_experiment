# VAE 이미지 생성 실험

이 프로젝트는 Stability AI의 `sd-vae-ft-ema` 체크포인트를 사용하여 latent space에서 랜덤 샘플링하고 VAE 디코더를 통해 이미지를 생성하는 실험입니다.

## 설치 방법

### 옵션 1: Conda/Mamba 환경 (권장)
```bash
# Mamba 사용 (miniforge 설치된 경우, 더 빠름)
mamba env create -f environment.yml
mamba activate vae_experiment

# 또는 일반 conda 사용
conda env create -f environment.yml
conda activate vae_experiment
```

### 옵션 2: Python venv + pip
```bash
# 가상환경 생성
python -m venv vae_env
source vae_env/bin/activate  # macOS/Linux
# 또는
vae_env\Scripts\activate  # Windows

# 패키지 설치
pip install -r requirements.txt
```

## 사용 방법

### 기본 실행
```bash
python vae_sampling.py
```

이 명령어는 다음 작업을 수행합니다:
1. 4개의 기본 이미지 생성 및 표시
2. 다양한 스케일로 이미지 생성하여 비교
3. 더 큰 해상도(768x768)로 2개의 이미지 생성 및 저장

### 코드 구조

- `VAEImageGenerator`: 메인 클래스
  - `sample_from_latent_space()`: latent space에서 랜덤 샘플링
  - `decode_latent_to_image()`: latent 벡터를 이미지로 디코딩
  - `generate_images()`: 여러 이미지 생성 및 저장
  - `generate_with_different_scales()`: 다양한 스케일로 이미지 생성

### 주요 특징

- **자동 디바이스 감지**: CUDA가 사용 가능하면 GPU를 사용하고, 그렇지 않으면 CPU를 사용
- **다양한 해상도 지원**: latent space 크기를 조정하여 다른 해상도의 이미지 생성
- **스케일링 실험**: 다양한 스케일 팩터로 이미지 생성하여 결과 비교
- **자동 저장**: 생성된 이미지를 타임스탬프가 포함된 폴더에 자동 저장

### 예상 결과

- 생성되는 이미지는 512x512 픽셀 (latent 64x64 기준)
- VAE가 학습된 데이터셋의 특성에 따라 다양한 패턴과 텍스처가 나타날 수 있음
- 완전히 랜덤한 샘플링이므로 때로는 노이즈같은 이미지가 생성될 수 있음

### 문제 해결

1. **CUDA 메모리 부족**: 배치 크기나 이미지 해상도를 줄여보세요
2. **모델 다운로드 실패**: 인터넷 연결을 확인하고 Hugging Face에 접근 가능한지 확인하세요
3. **의존성 오류**: `pip install --upgrade` 명령어로 패키지를 최신 버전으로 업데이트하세요

## 실험 아이디어

- 다른 VAE 모델 사용해보기 (예: `stabilityai/sd-vae-ft-mse`)
- latent space의 특정 차원을 고정하고 다른 차원만 변경하여 변화 관찰
- 두 latent 벡터 사이의 보간(interpolation) 구현
- 실제 이미지를 인코딩한 후 디코딩하여 재구성 품질 확인
