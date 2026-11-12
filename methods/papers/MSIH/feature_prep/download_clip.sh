#!/usr/bin/env bash
set -e

mkdir -p weights

clip_sha="5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
clip_url="https://modelscope.cn/models/susetiankong/SC2_WM/resolve/master/ViT-B-16.pt"
clip_partial="weights/ViT-B-16.download"
clip_final="weights/ViT-B-16.pt"

check_weight() {
    [ -f "$1" ] &&
    printf '%s  %s\n' "$clip_sha" "$1" | sha256sum --check --status
}

if check_weight "$clip_final"; then
    echo "完整权重已存在，校验通过。"
    exit 0
fi

for attempt in {1..50}; do
    echo "下载尝试 ${attempt}/50"

    if ! check_weight "$clip_partial"; then
        curl --fail --location --continue-at - \
            --connect-timeout 30 \
            --speed-limit 1024 --speed-time 60 \
            --output "$clip_partial" "$clip_url" || true
    fi

    if check_weight "$clip_partial"; then
        mv "$clip_partial" "$clip_final"
        echo "下载完成，SHA256 校验通过：$clip_final"
        exit 0
    fi

    echo "尚未完成或校验未通过，5 秒后重试。"
    sleep 5
done

echo "重试次数已用完，保留下载进度。"
exit 1
