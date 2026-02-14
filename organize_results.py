import os
import shutil

def organize_files():
    result_dir = os.path.abspath(r"e:\Projects\image-edit\result")
    
    if not os.path.exists(result_dir):
        print(f"Directory not found: {result_dir}")
        return

    # List all files in the result directory
    files = [f for f in os.listdir(result_dir) if os.path.isfile(os.path.join(result_dir, f))]
    
    # Group files by base name
    # We know the base names are "t01_0033 - 副本", etc.
    # The files end with _step1.png, _raw.shp, etc.
    # A robust way is to split by common suffixes or just iterate through known prefixes if we had them.
    # But since we don't want to hardcode prefixes, let's infer them.
    # The suffix starts after the last occurrence of " - 副本" plus some suffix?
    # Or simpler: The base name is everything before "_step" or "_raw" or "_smoothed".
    
    for filename in files:
        # Determine the folder name (base name)
        base_name = None
        
        # Check for known suffixes and strip them
        suffixes = [
            "_step1.png", "_step2.png", "_step3.png",
            "_raw.geojson", "_raw.shp", "_raw.shx", "_raw.dbf",
            "_smoothed.geojson", "_smoothed.shp", "_smoothed.shx", "_smoothed.dbf"
        ]
        
        for suffix in suffixes:
            if filename.endswith(suffix):
                base_name = filename[:-len(suffix)]
                break
        
        if base_name:
            # Create directory
            target_dir = os.path.join(result_dir, base_name)
            if not os.path.exists(target_dir):
                os.makedirs(target_dir)
                print(f"Created directory: {target_dir}")
            
            # Move file
            src_path = os.path.join(result_dir, filename)
            dst_path = os.path.join(target_dir, filename)
            
            try:
                shutil.move(src_path, dst_path)
                print(f"Moved {filename} -> {base_name}/")
            except Exception as e:
                print(f"Error moving {filename}: {e}")
        else:
            print(f"Skipping unrecognized file: {filename}")

if __name__ == "__main__":
    organize_files()
