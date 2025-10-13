#!/bin/bash
if [ ! -d "./data" ]; then
  mkdir ./data
fi

curl -L -o ./social-anxiety-dataset.zip https://www.kaggle.com/api/v1/datasets/download/natezhang123/social-anxiety-dataset
unzip social-anxiety-dataset.zip -d ./data
rm social-anxiety-dataset.zip
