#!/bin/bash
# usage: id name
while read id name; do
  [ -z "$id" ] && continue
  f="papers/${id}_${name}.pdf"
  [ -s "$f" ] && continue
  curl -sL -A "Mozilla/5.0 research-workspace" --max-time 120 "https://arxiv.org/pdf/$id" -o "$f"
  if ! head -c 4 "$f" | grep -q %PDF; then echo "FAIL $id"; rm -f "$f"; else echo "ok $id $(du -h $f|cut -f1)"; fi
  sleep 1
done
