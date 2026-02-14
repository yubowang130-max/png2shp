import os
import sys
import json
import requests
import time
from typing import Optional
from dotenv import load_dotenv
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

def process_image(image_path: str, instruction: str, output_path: str):
    """
    Uses Qwen-Image-Edit model to edit an image based on instructions.
    """
    print(f"Calling Qwen-Image-Edit with instruction: '{instruction}'")
    print(f"Input image: {image_path}")
    
    if not os.path.exists(image_path):
        return f"Error: File {image_path} not found."

    abs_path = os.path.abspath(image_path)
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
                if isinstance(result_content, list) and len(result_content) > 0:
                    image_url = result_content[0].get('image')
                    if image_url:
                        # Ensure directory exists
                        os.makedirs(os.path.dirname(output_path), exist_ok=True)
                        
                        # Download the result
                        print(f"Downloading result to {output_path}...")
                        download_image(image_url, output_path)
                        return f"Success: Image saved to {output_path}"
                    else:
                        return "Error: No image URL in response."
                else:
                    return f"Error: Unexpected result format: {result_content}"
            else:
                return f"Error: No choices in response: {response}"
        else:
            return f"Error: API returned status {response.status_code}: {response.message}"

    except Exception as e:
        return f"Exception during API call: {e}"

def main():
    if not ensure_api_key():
        return

    # Configuration
    data_dir = r"e:\Projects\image-edit\data\地球化学\01-原始数据"
    output_root = r"e:\Projects\image-edit\test_results"
    
    # Prompt to test
    instruction = "去除图片中的网格线、图框，二值化（线段为黑色、背景为白色），忽略一切数字与地理标识，保存PNG文件"

    # Files to process
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg')) and '0033' in f]
    
    print(f"Found {len(files)} images to process.")
    
    for filename in files:
        base_name = os.path.splitext(filename)[0]
        image_path = os.path.join(data_dir, filename)
        
        # Create image-specific subfolder in output directory
        image_output_dir = os.path.join(output_root, base_name)
        os.makedirs(image_output_dir, exist_ok=True)
        
        output_path = os.path.join(image_output_dir, f"{base_name}_test_output.png")
        
        if os.path.exists(output_path):
            print(f"Output already exists for {filename}, skipping.")
            continue
            
        print(f"\nProcessing {filename}...")
        result = process_image(image_path, instruction, output_path)
        print(result)
        
        # Add delay to avoid rate limiting
        time.sleep(2)

if __name__ == "__main__":
    main()
