import torch

print(f"PyTorch Sürümü: {torch.__version__}")
print(f"CUDA Kullanılabilir mi: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"PyTorch CUDA Sürümü: {torch.version.cuda}")
    print(f"Kullanılan Ekran Kartı: {torch.cuda.get_device_name(0)}")
    
    # Basit bir tensör testi ile GPU işlemini doğrulama
    x = torch.tensor([1.0, 2.0, 3.0]).to("cuda")
    print(f"GPU Tensör Testi Başarılı: {x.device}")
else:
    print("Uyarı: PyTorch şu anda CPU üzerinde çalışıyor.")