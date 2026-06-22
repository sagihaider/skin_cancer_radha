# Dataset Folder

Do not commit the dataset to GitHub.

Expected external dataset layout:

```text
/path/to/isic-dicm-17k/
├── images/
│   ├── ISIC_xxxxx.jpg
│   └── ...
└── isic-dicm-17k.csv
```

The training command should point to the external dataset location:

```bash
python src/train_stage1.py --data-dir /path/to/isic-dicm-17k --output-dir outputs/stage1
```
