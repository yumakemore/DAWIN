python3 - << 'EOF'
import boto3, pathlib
from botocore import UNSIGNED
from botocore.config import Config

out = pathlib.Path("data/physionet2012")
(out / "set-a").mkdir(parents=True, exist_ok=True)
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

print("Downloading Outcomes-a.txt...")
s3.download_file("physionet-open", "challenge-2012/1.0.0/Outcomes-a.txt", str(out / "Outcomes-a.txt"))

print("Downloading set-a patient files...")
paginator = s3.get_paginator("list_objects_v2")
count = 0
for page in paginator.paginate(Bucket="physionet-open", Prefix="challenge-2012/1.0.0/set-a/"):
    for obj in page.get("Contents", []):
        key = obj["Key"]
        if key.endswith(".txt"):
            s3.download_file("physionet-open", key, str(out / "set-a" / pathlib.Path(key).name))
            count += 1
            if count % 1000 == 0:
                print(f"  Downloaded {count} files...")

print(f"Done! Outcomes-a.txt ({(out / 'Outcomes-a.txt').stat().st_size:,} bytes) + {count} set-a files.")
EOF

