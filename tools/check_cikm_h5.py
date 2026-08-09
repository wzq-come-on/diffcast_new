import h5py

def main():
    file_path = "/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5"  # 替换为实际路径
    with h5py.File(file_path, "r") as f:
        print("Root keys:", list(f.keys()))
        
        for split in ["train", "valid", "test"]:
            print(f"\n==== {split} ====")
            obj = f[split]
            
            if isinstance(obj, h5py.Group):
                # 如果是 Group，列出子键
                keys = list(obj.keys())[:5]
                print(f"Sub-keys (first 5): {keys}")
                for k in keys:
                    print(f"  {k}: shape={obj[k].shape}, dtype={obj[k].dtype}")
            else:
                # 如果是 Dataset，直接打印属性
                print(f"Type: Dataset")
                print(f"Shape: {obj.shape}")
                print(f"Dtype: {obj.dtype}")
                
            # 打印对应的 _len
            len_key = f"{split}_len"
            if len_key in f:
                print(f"{len_key}: {f[len_key][()]}")

if __name__ == "__main__":
    main()