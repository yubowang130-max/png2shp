import os
import sys

# Add current directory to path so we can import main
sys.path.append(os.getcwd())

from main import image_to_geojson_tool, geojson_to_shp_tool

def main():
    image_path = os.path.abspath(r"e:\Projects\image-edit\data\qwen_output_001_edit_edit.png")
    
    if not os.path.exists(image_path):
        print(f"Error: File {image_path} does not exist.")
        return

    print(f"--- Starting Extraction on {image_path} ---")
    
    # Step 4: Convert to GeoJSON
    print(f"\n--- Step 4: Converting PNG to GeoJSON ---")
    result4 = image_to_geojson_tool.invoke({"image_path": image_path})
    print(result4)

    # Extract output path from result4
    if "GeoJSON saved to: " in result4:
        geojson_path = result4.split("GeoJSON saved to: ")[1].strip()

        # Step 5: Convert to SHP
        print(f"\n--- Step 5: Converting GeoJSON to SHP ---")
        result5 = geojson_to_shp_tool.invoke({"geojson_path": geojson_path})
        print(result5)

if __name__ == "__main__":
    main()
