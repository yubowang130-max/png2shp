import os
import sys
import json
import requests
import cv2
import numpy as np
from typing import Optional, List, Tuple
from dotenv import load_dotenv

# Import scipy for smoothing
# Removed scipy dependency to use geometric Chaikin smoothing instead
splprep = None
splev = None

try:
    import shapefile
except ImportError:
    print("Warning: pyshp not installed. Shapefile tools will not work.")
    shapefile = None

# Try importing LangChain components with fallbacks
try:
    from langchain.tools import tool
    from langchain_community.chat_models import ChatTongyi
    from langchain_core.prompts import ChatPromptTemplate
    # Try to import AgentExecutor
    try:
        from langchain.agents import AgentExecutor, create_tool_calling_agent
    except ImportError:
        try:
            from langchain.agents.agent import AgentExecutor
            from langchain.agents import create_tool_calling_agent
        except ImportError:
            print("Could not import AgentExecutor. Will run tools directly.")
            AgentExecutor = None
except ImportError as e:
    print(f"LangChain import error: {e}")
    sys.exit(1)

import dashscope
from dashscope import MultiModalConversation

# Load environment variables
load_dotenv()

def ensure_api_key():
    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        print("\n" + "!"*50)
        print("CRITICAL WARNING: DASHSCOPE_API_KEY is missing in .env file.")
        print("Please edit the .env file and add your Alibaba Cloud DashScope API Key.")
        print("Example: DASHSCOPE_API_KEY=sk-...")
        print("!"*50 + "\n")
        return False
    
    # Explicitly set the API key for the SDK
    dashscope.api_key = key
    return True

def download_image(url: str, save_path: str):
    """Downloads an image from a URL."""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Image saved to {save_path}")
        return save_path
    except Exception as e:
        print(f"Error downloading image: {e}")
        return None

def chaikin_smooth(points, iterations=1):
    """
    Applies Chaikin's corner cutting algorithm to smooth a polygon/polyline.
    This is much safer than B-Splines as it stays within the convex hull
    and doesn't create loops or overshoot.
    """
    if len(points) < 3:
        return points

    curr_points = points
    # Check if closed loop
    is_closed = (curr_points[0] == curr_points[-1])
    
    # If closed, we can treat it cyclically. 
    # But for simplicity, we'll just process the segments.
    # If it is closed, we remove the last point (duplicate of first) for processing
    # and add it back later, or handle wrap around.
    # Let's handle it as a simple list of segments.

    for _ in range(iterations):
        new_points = []
        
        # If closed, we want to smooth the closing corner too.
        # Efficient way:
        if is_closed:
            # P0, P1, ..., Pn-1 (where P0==Pn)
            # Unique points are P0...Pn-1
            unique_pts = curr_points[:-1]
            cnt = len(unique_pts)
            for i in range(cnt):
                p0 = unique_pts[i]
                p1 = unique_pts[(i + 1) % cnt]
                
                # Q = 0.75*P0 + 0.25*P1
                # R = 0.25*P0 + 0.75*P1
                Q = [0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]
                R = [0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]
                
                new_points.append(Q)
                new_points.append(R)
            
            # Close the loop
            new_points.append(new_points[0])
            
        else:
            # Open polyline: Keep first and last points fixed
            new_points.append(curr_points[0])
            for i in range(len(curr_points) - 1):
                p0 = curr_points[i]
                p1 = curr_points[i+1]
                
                Q = [0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]
                R = [0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]
                
                new_points.append(Q)
                new_points.append(R)
            new_points.append(curr_points[-1])
            
        curr_points = new_points

    # Round to integers
    return [[int(p[0]), int(p[1])] for p in curr_points]

@tool
def qwen_image_edit_tool(image_path: str, instruction: str, output_path: Optional[str] = None) -> str:
    """
    Uses Qwen-Image-Edit-Max model to edit an image based on instructions.
    Useful for tasks like binarization, style transfer, or object manipulation.
    """
    print(f"Calling Qwen-Image-Edit with instruction: '{instruction}' for image: {image_path}")
    
    if not os.path.exists(image_path):
        return f"Error: File {image_path} not found."

    abs_path = os.path.abspath(image_path)
    # DashScope usually supports file:// for local files in Python SDK
    file_url = f"file://{abs_path}"
    
    messages = [
        {
            "role": "user",
            "content": [
                {"image": file_url},
                {"text": instruction}
            ]
        }
    ]

    try:
        # Check if dashscope has the attribute
        if not hasattr(MultiModalConversation, 'call'):
            return "Error: dashscope.MultiModalConversation has no 'call' method. Update dashscope SDK."

        response = MultiModalConversation.call(
            model="qwen-image-edit", 
            messages=messages,
            n=1,
            size="1024*1024" 
        )

        if response.status_code == 200:
            if response.output and response.output.choices:
                result_content = response.output.choices[0].message.content
                # The content is a list of dicts, e.g. [{'image': 'url'}]
                if isinstance(result_content, list) and len(result_content) > 0:
                    image_url = result_content[0].get('image')
                    if image_url:
                        if output_path:
                            final_output_path = output_path
                            # Ensure directory exists
                            os.makedirs(os.path.dirname(final_output_path), exist_ok=True)
                        else:
                            # Generate output filename
                            # Check if we should change extension to png based on instruction or just default
                            base_name = os.path.basename(image_path)
                            name_part, ext_part = os.path.splitext(base_name)
                            
                            # Avoid repeated prefixes if running in pipeline
                            if name_part.startswith("qwen_output_"):
                                new_name = f"{name_part}_edit{ext_part}"
                            else:
                                new_name = f"qwen_output_{name_part}{ext_part}"
                            
                            # If instruction asks for PNG, let's try to respect that in filename
                            if "PNG" in instruction.upper():
                                 new_name = os.path.splitext(new_name)[0] + ".png"

                            final_output_path = os.path.join(os.path.dirname(abs_path), new_name)

                        download_image(image_url, final_output_path)
                        # Return a structured string or just the path for easier parsing if needed, 
                        # but for Tool compatibility we keep it descriptive, but we can append the path in a fixed format.
                        return f"Successfully processed image. Saved at: {final_output_path}"
                return f"Error: Unexpected content format: {result_content}"
            else:
                return f"Error: Unexpected response format: {response}"
        else:
            return f"Error calling API: {response.code} - {response.message}"

    except Exception as e:
        return f"Exception occurred: {str(e)}"

@tool
def opencv_binarize_contour_tool(image_path: str) -> str:
    """
    Uses OpenCV to perform precise binarization and contour extraction.
    """
    print(f"Running OpenCV binarization on {image_path}")
    if not os.path.exists(image_path):
        return "Error: File not found."
    
    try:
        # img = cv2.imread(image_path)
        # Use imdecode to support Chinese paths on Windows
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            return "Error: Could not read image."
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Binarize
        ret, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw contours
        contour_img = np.ones_like(img) * 255
        cv2.drawContours(contour_img, contours, -1, (0, 0, 0), 2)
        
        base_dir = os.path.dirname(image_path)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        bin_path = os.path.join(base_dir, f"{base_name}_binary.jpg")
        contour_path = os.path.join(base_dir, f"{base_name}_contour.jpg")
        
        cv2.imwrite(bin_path, binary)
        cv2.imwrite(contour_path, contour_img)
        
        return f"OpenCV processing complete.\nBinary: {bin_path}\nContour: {contour_path}"
        
    except Exception as e:
        return f"OpenCV Error: {str(e)}"

@tool
def image_to_geojson_tool(image_path: str, output_base_path: Optional[str] = None) -> str:
    """
    Extracts contours from a binary image and saves them as GeoJSON.
    Uses OpenCV findContours logic.
    """
    print(f"Converting image to GeoJSON: {image_path}")
    if not os.path.exists(image_path):
        return "Error: File not found."
        
    try:
        # img = cv2.imread(image_path)
        # Use imdecode to support Chinese paths on Windows
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            return "Error: Could not read image."
            
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        # Ensure binary (inverted if lines are black on white)
        # Assuming white background (high intensity) and black lines (low intensity)
        # We need lines to be white for findContours
        mean_val = np.mean(gray)
        if mean_val > 127: # White background
            # Invert so lines are white
            ret, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        else: # Black background
            ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            
        # Import skimage for better skeletonization
        from skimage.morphology import skeletonize
        from skimage.util import img_as_bool

        # Skeletonize to get centerlines (1px width) using Zhang-Suen algorithm
        # This guarantees connectivity and is much better than simple erosion
        # Convert binary (0,255) to boolean for skimage
        binary_bool = binary > 0
        skel_bool = skeletonize(binary_bool)
        binary = (skel_bool * 255).astype(np.uint8)
        
        # Pruning: Remove small spurs (optional but recommended for "clean" lines)
        # We can do this by finding branch points and endpoints
        # But for now, let's trust skeletonize is clean enough. 
        # If needed, we can filter short contours later.
             
        # Use RETR_TREE to get full hierarchy
        # We will filter to keep only the "Outer" contours of the lines
        # Hierarchy: [Next, Previous, First_Child, Parent]
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if hierarchy is None:
            return "Error: No contours found."
            
        hierarchy = hierarchy[0] # Get the actual array
        
        features = []
        features_smooth_list = []
        height, width = img.shape[:2] # Get image dimensions for flipping
        
        for i, cnt in enumerate(contours):
            # Check depth level
            # Level 0: Outer boundary of a shape (Keep)
            # Level 1: Inner boundary (Hole) of a shape (Discard)
            # Level 2: Outer boundary of a nested shape (Keep)
            # ...
            # We want even depth levels (0, 2, 4...)
            
            depth = 0
            parent_idx = hierarchy[i][3]
            while parent_idx != -1:
                depth += 1
                parent_idx = hierarchy[parent_idx][3]
                
            if depth % 2 != 0:
                continue # Skip odd levels (inner holes)

            # Simplify contour slightly to reduce points
            epsilon = 0.001 * cv2.arcLength(cnt, True) # Small epsilon for high precision
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            
            if len(approx) < 2:
                continue
                
            # Convert to list of points [x, y]
            # Flip Y axis: new_y = height - y
            points = []
            for point in approx:
                x, y = point[0]
                flipped_y = height - y
                points.append([int(x), int(flipped_y)])
            
            # Close the loop if it's a polygon
            if not np.array_equal(points[0], points[-1]):
                points.append(points[0])

            # 1. Raw Version (No smoothing)
            feature_raw = {
                "type": "Feature",
                "geometry": {
                    "type": "LineString", # Or Polygon if filled
                    "coordinates": points
                },
                "properties": {
                    "id": len(features)
                }
            }
            features.append(feature_raw)

            # 2. Smoothed Version (Chaikin)
            # Use Chaikin smoothing (Geometric corner cutting)
            # iterations=1 (minimal/most cautious smoothing)
            points_smooth = chaikin_smooth(points, iterations=1)
            feature_smooth = {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": points_smooth
                },
                "properties": {
                    "id": len(features_smooth_list)
                }
            }
            features_smooth_list.append(feature_smooth)
            
        geojson_raw = {
            "type": "FeatureCollection",
            "features": features
        }

        geojson_smooth = {
            "type": "FeatureCollection",
            "features": features_smooth_list
        }
        
        if output_base_path:
             # Ensure directory exists
            os.makedirs(os.path.dirname(output_base_path), exist_ok=True)
            output_path_raw = output_base_path + "_raw.geojson"
            output_path_smooth = output_base_path + "_smoothed.geojson"
        else:
            output_path_raw = os.path.splitext(image_path)[0] + "_raw.geojson"
            output_path_smooth = os.path.splitext(image_path)[0] + "_smoothed.geojson"

        with open(output_path_raw, 'w') as f:
            json.dump(geojson_raw, f)

        with open(output_path_smooth, 'w') as f:
            json.dump(geojson_smooth, f)
            
        return f"GeoJSONs saved to:\nRaw: {output_path_raw}\nSmoothed: {output_path_smooth}"
        
    except Exception as e:
        return f"Error creating GeoJSON: {str(e)}"

@tool
def geojson_to_shp_tool(geojson_path: str) -> str:
    """
    Converts a GeoJSON file to ESRI Shapefile format (.shp).
    """
    print(f"Converting GeoJSON to SHP: {geojson_path}")
    if not shapefile:
        return "Error: pyshp not installed."
        
    if not os.path.exists(geojson_path):
        return "Error: File not found."
        
    try:
        with open(geojson_path, 'r') as f:
            data = json.load(f)
            
        output_base = os.path.splitext(geojson_path)[0]
        
        # Create a writer
        w = shapefile.Writer(output_base)
        w.field('ID', 'N') # Add an ID field
        
        for feature in data['features']:
            geom_type = feature['geometry']['type']
            coords = feature['geometry']['coordinates']
            
            if geom_type == 'LineString':
                w.line([coords])
            elif geom_type == 'Polygon':
                # Shapefile expects a list of lists of points for polygons
                w.poly(coords)
            elif geom_type == 'Point':
                w.point(coords[0], coords[1])
                
            # Add record (properties)
            w.record(feature['properties'].get('id', 0))
            
        w.close()
        
        return f"Shapefile saved to: {output_base}.shp"
        
    except Exception as e:
        return f"Error creating SHP: {str(e)}"

import glob
import time

def main():
    if not ensure_api_key():
        # Fallback to OpenCV only if no key, just to demonstrate capability
        print("Falling back to OpenCV tool only (since API Key is missing)...")
        image_path = os.path.abspath(r"e:\Projects\image-edit\data\001.jpg")
        print(opencv_binarize_contour_tool(image_path))
        return

    # Define directories
    input_dir = os.path.abspath(r"e:\Projects\image-edit\data\地球化学\01-原始数据")
    output_dir = os.path.abspath(r"e:\Projects\image-edit\result")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Get all jpg files
    # Use glob to find files, handle Chinese characters in path safely
    # If standard glob fails with non-ascii, we might need to listdir and filter
    if os.path.exists(input_dir):
        image_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    else:
        print(f"Input directory not found: {input_dir}")
        return

    print(f"Found {len(image_files)} images to process in {input_dir}")
    
    # Filter for 0033 only
    image_files = [f for f in image_files if "0033" in os.path.basename(f)]
    print(f"Filtered to {len(image_files)} images (0033 only)")

    for image_path in image_files:
        try:
            print(f"\n{'='*50}")
            print(f"Processing: {os.path.basename(image_path)}")
            print(f"{'='*50}")
            
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            
            # Create subfolder for this image
            image_output_dir = os.path.join(output_dir, base_name)
            if not os.path.exists(image_output_dir):
                os.makedirs(image_output_dir)

            # Define subdirectories for images and GIS files
            img_subdir = os.path.join(image_output_dir, "images")
            gis_subdir = os.path.join(image_output_dir, "gis")
            os.makedirs(img_subdir, exist_ok=True)
            os.makedirs(gis_subdir, exist_ok=True)
            
            # Step 1: Remove grid lines and frame
            step1_output_path = os.path.join(img_subdir, f"{base_name}_step1.png")
            
            if os.path.exists(step1_output_path):
                print(f"Step 1 output exists: {step1_output_path}, skipping.")
            else:
                instruction_step1 = "这是一个地球化学等值线图，去除图片中的网格线、图框，保存PNG文件"
                print(f"Step 1: {instruction_step1}")
                res = qwen_image_edit_tool.invoke({
                    "image_path": image_path, 
                    "instruction": instruction_step1,
                    "output_path": step1_output_path
                })
                print(f"Step 1 Result: {res}")
                time.sleep(2)  # Delay between requests

            if not os.path.exists(step1_output_path):
                print(f"Step 1 failed for {base_name}. Skipping subsequent steps.")
                continue

            # Step 2: Binarize and white fill
            step2_output_path = os.path.join(img_subdir, f"{base_name}_step2.png")
            if os.path.exists(step2_output_path):
                print(f"Step 2 output exists: {step2_output_path}, skipping.")
            else:
                instruction_step2 = "请对此图片进行二值化，图中所有图形的填充颜色均设置为白色，结果输出PNG文件"
                print(f"Step 2: {instruction_step2}")
                res = qwen_image_edit_tool.invoke({
                    "image_path": step1_output_path,
                    "instruction": instruction_step2,
                    "output_path": step2_output_path
                })
                print(f"Step 2 Result: {res}")
                time.sleep(2)

            if not os.path.exists(step2_output_path):
                 print(f"Step 2 failed for {base_name}. Skipping subsequent steps.")
                 continue

            # Use Step 2 output directly for vectorization
            final_image_path = step2_output_path

            # Step 3: Convert to GeoJSON (using OpenCV)
            print("Step 3: Converting to GeoJSON...")
            # Output: {image_output_dir}/gis/{base_name}_raw.geojson and _smoothed.geojson
            
            geojson_raw_output_path = os.path.join(gis_subdir, f"{base_name}_raw.geojson")
            geojson_smoothed_output_path = os.path.join(gis_subdir, f"{base_name}_smoothed.geojson")
            
            if os.path.exists(geojson_raw_output_path) and os.path.exists(geojson_smoothed_output_path):
                 print(f"GeoJSON outputs exist, skipping.")
            else:
                image_to_geojson_tool.invoke({
                    "image_path": final_image_path,
                    "output_base_path": os.path.join(gis_subdir, base_name)
                })
            
            # Step 6: Convert to SHP
            # Check if SHPs already exist
            output_base_path = os.path.join(gis_subdir, base_name)
            raw_shp = f"{output_base_path}_raw.shp"
            smoothed_shp = f"{output_base_path}_smoothed.shp"

            if os.path.exists(geojson_raw_output_path) and not os.path.exists(raw_shp):
                print(f"Step 6a: Converting Raw GeoJSON to SHP...")
                print(geojson_to_shp_tool.invoke({"geojson_path": geojson_raw_output_path}))
                
            if os.path.exists(geojson_smoothed_output_path) and not os.path.exists(smoothed_shp):
                print(f"Step 6b: Converting Smoothed GeoJSON to SHP...")
                print(geojson_to_shp_tool.invoke({"geojson_path": geojson_smoothed_output_path}))
                
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue

if __name__ == "__main__":
    main()
