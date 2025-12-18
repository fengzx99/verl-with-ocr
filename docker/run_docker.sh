export IMAGE_NAME=docker.1ms.run/verlai/verl:vllm011.dev7  

docker run --gpus all -idt --rm \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /iflytek:/iflytek \
    -v /iflytek1:/iflytek1 \
    --name verl_dots \
    $IMAGE_NAME \
    bash