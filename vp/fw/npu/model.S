/* 把 TFLite 模型檔原封不動放進 DTCM (.data)。路徑由 build.sh 以 -DMODEL_PATH 傳入。 */
        .section .data.model, "aw", @progbits
        .balign 16
        .global resnet8_model_data
resnet8_model_data:
        .incbin MODEL_PATH
        .global resnet8_model_data_end
resnet8_model_data_end:
        .balign 16
