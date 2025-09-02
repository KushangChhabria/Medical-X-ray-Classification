NIH ChestX-ray14 (Optional, Large ~40GB)
---------------------------------------

1) Download from the official NIH site (or mirrored hosting) and extract to:
   data/nih14/

2) Ensure you have the CSV listing image paths and multi-label annotations.

3) After download, you can train:
   python src/train.py --dataset nih14 --data_dir data/nih14 --arch resnet50 --epochs 3 --batch_size 32 --lr 3e-4 --out_dir models --num_classes 14 --multi_label

4) Evaluate similarly with src/evaluate.py. Grad-CAM works on single-label targets but can still visualize for multi-label predictions by choosing one class ID.

Note: Not included by default due to size.
