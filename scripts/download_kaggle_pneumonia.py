import argparse, os, zipfile, shutil, sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='data', help='Output directory')
    args = parser.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)
    target_dir = os.path.join(out, 'chest_xray')
    if os.path.exists(target_dir):
        print(f'[OK] Found existing dataset at {target_dir}')
        return

    # Use Kaggle API if installed/configured
    try:
        import kaggle
    except Exception as e:
        print('[ERROR] Kaggle package not installed or API not configured.')
        print('Install: pip install kaggle')
        print('Then place kaggle.json in ~/.kaggle/ (Linux/Mac) or %USERPROFILE%/.kaggle/ (Windows).')
        print('Dataset URL: https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia')
        sys.exit(1)

    print('[INFO] Downloading dataset via Kaggle API...')
    # This is the dataset slug
    os.system('kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p ' + out)

    # Find the downloaded zip
    zips = [f for f in os.listdir(out) if f.endswith('.zip')]
    if not zips:
        print('[ERROR] No zip found. Did Kaggle API download fail?')
        sys.exit(1)

    zip_path = os.path.join(out, zips[0])
    print('[INFO] Extracting', zip_path)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(out)

    # Clean up and validate structure
    os.remove(zip_path)
    if not os.path.isdir(target_dir):
        # Some archives unzip to "chest_xray" directory directly
        cand = os.path.join(out, 'chest_xray')
        if os.path.isdir(cand):
            print('[OK] Extracted to', cand)
        else:
            print('[ERROR] Unexpected directory structure.')
            sys.exit(1)
    print('[DONE] Dataset ready at', target_dir)

if __name__ == '__main__':
    main()
