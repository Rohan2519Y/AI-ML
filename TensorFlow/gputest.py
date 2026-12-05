
import tensorflow as tf
import time

print("GPU:", tf.config.list_physical_devices("GPU"))

SIZE = 8192
LOOPS = 20

with tf.device("/GPU:0"):
    a = tf.random.normal([SIZE, SIZE])
    b = tf.random.normal([SIZE, SIZE])

    @tf.function
    def heavy_gpu_work():
        i = tf.constant(0)
        total = tf.constant(0.0)

        def condition(i, total):
            return i < LOOPS

        def body(i, total):
            c = tf.matmul(a, b)
            total += tf.reduce_sum(c)
            return i + 1, total

        _, result = tf.while_loop(
            condition,
            body,
            (i, total),
            parallel_iterations=1
        )
        return result

    # Warm-up / compilation
    heavy_gpu_work().numpy()

    print("GPU stress test started. Press CTRL+C to stop.")

    count = 0
    start = time.perf_counter()

    try:
        while True:
            result = heavy_gpu_work()
            result.numpy()  # Wait for GPU completion
            count += LOOPS

            elapsed = time.perf_counter() - start
            print(
                f"Matmuls: {count} | "
                f"Time: {elapsed:.1f}s | "
                f"Speed: {count / elapsed:.2f} matmuls/sec"
            )

    except KeyboardInterrupt:
        print("Test stopped.")
