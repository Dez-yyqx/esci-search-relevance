"""从官方 Git LFS 下载完整数据；核对 LFS SHA256，避免误存指针文件。"""
import hashlib
import json
from pathlib import Path
import requests
import pyarrow.parquet as pq


def main():
    root = Path('data/raw')
    root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in ['shopping_queries_dataset_examples.parquet',
                 'shopping_queries_dataset_products.parquet',
                 'shopping_queries_dataset_sources.csv']:
        path = root / name
        base = 'https://raw.githubusercontent.com/amazon-science/esci-data/main/shopping_queries_dataset/'
        pointer = requests.get(base + name, timeout=60)
        pointer.raise_for_status()
        expected = None
        if pointer.content.startswith(b'version https://git-lfs'):
            expected = pointer.text.split('oid sha256:')[1].split()[0]
            url = 'https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/' + name
        else:
            url = base + name
        if not path.exists():
            temp = path.with_suffix(path.suffix + '.part')
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                with temp.open('wb') as f:
                    for chunk in response.iter_content(1024 * 1024):
                        f.write(chunk)
            temp.replace(path)
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        if expected and digest.hexdigest() != expected:
            raise ValueError(f'{name}: SHA256 校验失败')
        info = dict(file=name, bytes=path.stat().st_size, sha256=digest.hexdigest(), url=url)
        if name.endswith('.parquet'):
            info['rows'] = pq.ParquetFile(path).metadata.num_rows
        manifest.append(info)
        print(json.dumps(info), flush=True)
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
