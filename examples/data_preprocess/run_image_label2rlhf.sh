export PYTHONPATH=.:$PYTHONPATH
python examples/data_preprocess/convert_image_label2_rlhf.py \
    --input_train /iflytek/zxfeng/rl/datasets/gui_grounding \
    --output_dir /iflytek/zxfeng/rl/datasets/gui_grounding_rlhf

    # --input_test  /iflytek/zxfeng/multimodal-project/chart2table/my_chart2table_dataset/ \
