"""Time short training/validation samples; never save a trained model or read test."""
import argparse
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zodiac.common import load_classes, write_json
from zodiac.data import ImageDataset
from zodiac.engine import make_loader
from zodiac.models import build_model
import paddle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--model', choices=['vgg16', 'resnet18'], default='vgg16')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--output', default='.cache/gpu-benchmark.json')
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 2:
        parser.error('steps >= 1 and batch-size >= 2 required')
    assert paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0, 'GPU unavailable'
    paddle.set_device('gpu:0')
    paddle.seed(42)
    classes = load_classes(args.data_root)
    trainset = ImageDataset(args.data_root, 'train', classes, size=224, augmentation='basic')
    validset = ImageDataset(args.data_root, 'valid', classes, size=224)
    model = build_model(args.model, pretrained=True)
    optimizer = paddle.optimizer.Adam(learning_rate=0.0001, parameters=model.parameters())
    criterion = paddle.nn.CrossEntropyLoss()
    model.train()
    durations = []
    iterator = iter(make_loader(trainset, args.batch_size, True))
    for step in range(args.steps + 3):
        paddle.device.synchronize()
        start = time.perf_counter()
        images, labels = next(iterator)
        model_output = model(images)
        loss = criterion(model_output, labels)
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        # Match the synchronous metric reads used by the real training loop.
        float(loss)
        int((model_output.argmax(axis=1) == labels).astype('int64').sum())
        paddle.device.synchronize()
        elapsed = time.perf_counter() - start
        if step >= 3:
            durations.append(elapsed)
        print(f'{args.model} benchmark step={step + 1}/{args.steps + 3} seconds={elapsed:.3f}', flush=True)
    model.eval()
    valid_durations = []
    iterator = iter(make_loader(validset, args.batch_size))
    with paddle.no_grad():
        for step in range(6):
            paddle.device.synchronize()
            start = time.perf_counter()
            images, labels = next(iterator)
            model_output = model(images)
            float(criterion(model_output, labels))
            paddle.nn.functional.softmax(model_output, axis=1).numpy()
            labels.numpy()
            paddle.device.synchronize()
            if step > 0:
                valid_durations.append(time.perf_counter() - start)
    train_step = statistics.mean(durations)
    valid_step = statistics.mean(valid_durations)
    epoch = math.ceil(len(trainset) / args.batch_size) * train_step + math.ceil(len(validset) / args.batch_size) * valid_step
    result = {
        'model': args.model, 'gpu': paddle.device.cuda.get_device_name(),
        'paddle_version': paddle.__version__, 'image_size': 224,
        'batch_size': args.batch_size, 'warmup_steps': 3,
        'timed_train_steps': len(durations), 'train_step_seconds': train_step,
        'valid_step_seconds': valid_step, 'estimated_epoch_minutes': epoch / 60,
        'estimated_5_epochs_minutes': epoch * 5 / 60,
        'estimated_20_epochs_minutes': epoch * 20 / 60,
        'note': 'Short sample estimate including data iteration; excludes model load, fingerprinting, saving, charts and thermal variation. No trained weights saved; test set not read.',
    }
    write_json(args.output, result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
