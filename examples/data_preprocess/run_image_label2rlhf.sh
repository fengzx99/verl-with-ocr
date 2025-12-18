export PYTHONPATH=.:$PYTHONPATH
python examples/data_preprocess/convert_image_label2_rlhf.py \
    --input_train /iflytek/zxfeng/multimodal-project/chart2table/chiragtubakad-chart-to-table-mix/data \
    --output_dir /iflytek/zxfeng/multimodal-project/chart2table/rlhf_data/

    # --input_test  /iflytek/zxfeng/multimodal-project/chart2table/my_chart2table_dataset/ \
