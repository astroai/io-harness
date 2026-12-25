/* The least that a reader of plain numbers has to do: get the bytes from the file, and put them into new memory in the
 * byte order of the machine. least.py compiles and calls this. Nothing here knows a format.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { PIECE = 1 << 17 }; /* fits into the second cache, so that the swap finds the bytes there */

static int64_t get(int file, char *to, int64_t bytes, int64_t offset) {
    while (bytes) {
        ssize_t n = pread(file, to, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return -1;
        to += n, bytes -= n, offset += n;
    }
    return 0;
}

/* `n` big-endian items. */
static void copy(char *restrict to, const char *restrict from, int64_t n, int size) {
    if (size == 1) {
        memcpy(to, from, n);
    } else if (size == 2) {
        for (int64_t i = 0; i < n; i++) {
            uint16_t x;
            memcpy(&x, from + 2 * i, 2);
            x = __builtin_bswap16(x);
            memcpy(to + 2 * i, &x, 2);
        }
    } else if (size == 4) {
        for (int64_t i = 0; i < n; i++) {
            uint32_t x;
            memcpy(&x, from + 4 * i, 4);
            x = __builtin_bswap32(x);
            memcpy(to + 4 * i, &x, 4);
        }
    } else {
        for (int64_t i = 0; i < n; i++) {
            uint64_t x;
            memcpy(&x, from + 8 * i, 8);
            x = __builtin_bswap64(x);
            memcpy(to + 8 * i, &x, 8);
        }
    }
}

/* Some rows of a file with rows of `stride` bytes, and of each row some fields. */
struct field {
    int64_t offset; /* in the row */
    int64_t items;
    int64_t size; /* of an item. Negative when the bytes are in the right order already */
    char *to;
};

struct work {
    int file, fields;
    int64_t start, stride, first, last;
    const struct field *field;
    int64_t failed;
};

static void *rows(void *argument) {
    struct work *w = argument;
    char piece[PIECE + 64], *in = (char *)(((uintptr_t)piece + 63) & ~(uintptr_t)63);
    if (w->fields == 1 && w->field[0].offset == 0 && w->field[0].items * llabs(w->field[0].size) == w->stride) {
        /* neighbouring numbers, as in an image */
        const struct field *f = w->field;
        int size = (int)llabs(f->size);
        int64_t at = w->first * w->stride, end = w->last * w->stride;
        if (f->size < 0 || size == 1) {
            w->failed = get(w->file, f->to + at, end - at, w->start + at);
            return NULL;
        }
        for (; at < end && !w->failed; at += PIECE) {
            int64_t n = end - at < PIECE ? end - at : PIECE;
            if (!(w->failed = get(w->file, in, n, w->start + at)))
                copy(f->to + at, in, n / size, size);
        }
        return NULL;
    }
    int64_t many = PIECE / w->stride;
    if (!many) {
        w->failed = 1; /* rows that do not fit are not worth a special case */
        return NULL;
    }
    for (int64_t row = w->first; row < w->last && !w->failed; row += many) {
        int64_t n = w->last - row < many ? w->last - row : many;
        if ((w->failed = get(w->file, in, n * w->stride, w->start + row * w->stride)))
            break;
        for (int k = 0; k < w->fields; k++) {
            const struct field *f = &w->field[k];
            int size = (int)llabs(f->size);
            int64_t bytes = f->items * size;
            char *to = f->to + row * bytes;
            const char *from = in + f->offset;
            if (f->items == 1 && f->size == 4) {
                for (int64_t i = 0; i < n; i++)
                    copy(to + 4 * i, from + i * w->stride, 1, 4);
            } else if (f->items == 1 && f->size == 8) {
                for (int64_t i = 0; i < n; i++)
                    copy(to + 8 * i, from + i * w->stride, 1, 8);
            } else {
                for (int64_t i = 0; i < n; i++)
                    copy(to + i * bytes, from + i * w->stride, f->items, f->size < 0 ? 1 : size);
            }
        }
    }
    return NULL;
}

/* 0, or -1 when something went wrong. */
int least_rows(const char *path, int64_t start, int64_t stride, int64_t n, const struct field *field, int fields,
               int threads) {
    enum { MOST = 64 };
    pthread_t id[MOST];
    struct work work[MOST];
    int file = open(path, O_RDONLY), failed = 0;
    if (file < 0)
        return -1;
    threads = threads < 1 ? 1 : threads > MOST ? MOST : threads;
    for (int k = 0; k < threads; k++)
        work[k] = (struct work){file, fields, start, stride, n * k / threads, n * (k + 1) / threads, field, 0};
    int started = 1;
    for (; started < threads; started++)
        if (pthread_create(&id[started], NULL, rows, &work[started]))
            break;
    for (int k = started; k < threads; k++)
        rows(&work[k]);
    rows(&work[0]);
    for (int k = 1; k < started; k++)
        pthread_join(id[k], NULL);
    for (int k = 0; k < threads; k++)
        failed |= work[k].failed != 0;
    return close(file) || failed ? -1 : 0;
}

/* Boxes of `height` x `width` items from an image with `across` items in a row. */
int least_boxes(const char *path, int64_t start, int64_t across, int size, const int64_t *corner, int64_t n,
                int64_t height, int64_t width, char *to) {
    char in[1 << 16];
    int64_t bytes = width * size;
    int file = open(path, O_RDONLY), failed = file < 0 || bytes > (int64_t)sizeof in;
    for (int64_t k = 0; k < n && !failed; k++)
        for (int64_t y = 0; y < height && !failed; y++, to += bytes) {
            int64_t at = ((corner[2 * k] + y) * across + corner[2 * k + 1]) * size;
            if (!(failed = get(file, in, bytes, start + at) != 0))
                copy(to, in, width, size);
        }
    if (file >= 0)
        close(file);
    return failed ? -1 : 0;
}

/* The bytes of each file from `start` on. */
int least_bytes(const char *path, int64_t start, int64_t bytes, char *to) {
    int file = open(path, O_RDONLY);
    if (file < 0)
        return -1;
    int64_t failed = get(file, to, bytes, start);
    return close(file) || failed ? -1 : 0;
}

/* A new file with a header and big-endian items. */
int least_write(const char *path, const char *header, int64_t length, const char *from, int64_t n, int size,
                int64_t padding) {
    static const char zeros[4096];
    char piece[PIECE];
    int file = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file < 0)
        return -1;
    int failed = write(file, header, length) != length;
    for (int64_t at = 0; at < n && !failed; at += PIECE / size) {
        int64_t some = n - at < PIECE / size ? n - at : PIECE / size;
        copy(piece, from + at * size, some, size);
        failed = write(file, piece, some * size) != some * size;
    }
    failed |= padding && write(file, zeros, padding) != padding;
    return close(file) || failed ? -1 : 0;
}
