import os
import matplotlib.pyplot as plt

def plot_training_history(history, dataset_name="MNIST", save_dir="../models"):
    """
    Hàm vẽ biểu đồ Accuracy và Loss từ đối tượng history của Keras.
    Tự động trích xuất thông số (như epochs) và lưu biểu đồ ra thư mục.
    
    Tham số:
    - history: Đối tượng trả về từ lệnh model.fit()
    - dataset_name: Tên dataset ("MNIST" hoặc "EMNIST")
    - save_dir: Thư mục lưu ảnh biểu đồ
    """
    
    # Đảm bảo thư mục lưu trữ tồn tại
    os.makedirs(save_dir, exist_ok=True)
    
    # Lấy dữ liệu từ history
    acc = history.history['accuracy']
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history['loss']
    val_loss = history.history.get('val_loss', [])

    # Số lượng epoch thực tế (VD: MNIST là 5, EMNIST là 30)
    epochs = range(1, len(acc) + 1)

    # Thiết lập phong cách nền tối (Dark mode) giống slide AI
    plt.style.use('dark_background')
    
    # Tạo khung hình với 2 biểu đồ nằm ngang nhau
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'{dataset_name} CNN - Kết quả huấn luyện ({len(acc)} Epochs)', 
                 fontsize=16, fontweight='bold', color='white')

    # ==========================================
    # 1. BIỂU ĐỒ ACCURACY
    # ==========================================
    ax1.plot(epochs, acc, color='#00e5ff', linestyle='-', linewidth=2.5, label='Training Accuracy')
    if val_acc:
        ax1.plot(epochs, val_acc, color='#00e5ff', linestyle='--', linewidth=2.5, alpha=0.7, label='Validation Accuracy')
    
    ax1.set_title(f'{dataset_name} Accuracy', fontsize=14, color='white', pad=15)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)

    # ==========================================
    # 2. BIỂU ĐỒ LOSS
    # ==========================================
    ax2.plot(epochs, loss, color='#b026ff', linestyle='-', linewidth=2.5, label='Training Loss')
    if val_loss:
        ax2.plot(epochs, val_loss, color='#b026ff', linestyle='--', linewidth=2.5, alpha=0.7, label='Validation Loss')
    
    ax2.set_title(f'{dataset_name} Loss', fontsize=14, color='white', pad=15)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)

    # Căn chỉnh layout
    plt.tight_layout()
    
    # ==========================================
    # LƯU BIỂU ĐỒ VÀ HIỂN THỊ
    # ==========================================
    # Lưu file với định dạng: ../models/mnist_training_history.png
    file_name = f"{dataset_name.lower()}_training_history.png"
    save_path = os.path.join(save_dir, file_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 Đã lưu biểu đồ tại: {save_path}")

    plt.show()

# ==========================================
# CÁCH SỬ DỤNG TRONG FILE TRAIN (Ví dụ minh họa):
# ==========================================
if __name__ == "__main__":
    pass
    
