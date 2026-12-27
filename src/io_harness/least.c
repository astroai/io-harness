/* The least that a reader of plain numbers has to do: get the bytes from the file, and put them into memory in the byte
 * order of the machine. least.py compiles and calls this. Nothing here knows a format.
 *
 * There are several ways to do it, and which is the quickest depends on the machine and on the size. So each function
 * takes a way, and least.py tries them.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

enum { MAP = 1 };    /* look at the pages of the system, and do not copy them first */
enum { STREAM = 2 }; /* write large answers past the caches */
enum { WHOLE = 4 };  /* ask the disk for a box as one range, and not for each of its rows */
enum { HELP = 8 };   /* ask the disk from several threads, which only wait for it */
enum { BLOCKS = 16 };  /* write large answers past the caches in small blocks */
enum { LARGE = 32 };   /* wait for the disk in a few large reads. Some disks are quicker so than when asked ahead */
enum { STEP = 1 << 23 };  /* bytes of such a read */
enum { PIECE = 1 << 17 }; /* fits into the second cache, so that the swap finds the bytes there */
enum { FIRST = 1 << 14 }; /* and this fits into the first one, for rows that many fields pass over */

/* For loops over rows: compilers know instructions that gather and scatter numbers, but these are slower than one move
 * after the other. */
#ifdef __clang__
#define SCALAR
#else
#define SCALAR __attribute__((optimize("no-tree-vectorize")))
#endif

struct source {
    int file;
    int cold;
    char *map;
    int64_t length;
};

/* The bytes of a file up to `end`. NULL when that fails. */
struct source *least_open(const char *path, int64_t end, int way, int cold) {
    struct source *s = malloc(sizeof *s);
    if (!s)
        return NULL;
    *s = (struct source){open(path, O_RDONLY | O_CLOEXEC), cold, NULL, end};
    if (s->file >= 0 && way & MAP) {
        s->map = mmap(NULL, end, PROT_READ, MAP_SHARED, s->file, 0);
        if (s->map == MAP_FAILED)
            close(s->file), s->file = -1;
    }
    if (s->file < 0) {
        free(s);
        return NULL;
    }
    return s;
}

void least_warm(struct source *s) {
    s->cold = 0;
}

void least_close(struct source *s) {
    if (s->map)
        munmap(s->map, s->length);
    close(s->file);
    free(s);
}

static void ahead(const struct source *s, int64_t offset, int64_t bytes) {
    posix_fadvise(s->file, offset, bytes, POSIX_FADV_WILLNEED);
}

enum { HELPERS = 8 };

struct help {
    const struct source *source;
    int64_t from, to;
};

static void *help(void *argument) {
    struct help *h = argument;
    const int64_t step = 1 << 20;
    for (int64_t at = h->from; at < h->to; at += HELPERS * step)
        ahead(h->source, at, h->to - at < step ? h->to - at : step);
    return NULL;
}

static int get(const struct source *s, char *to, int64_t bytes, int64_t offset) {
    while (bytes) {
        ssize_t n = pread(s->file, to, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return -1;
        to += n, bytes -= n, offset += n;
    }
    return 0;
}

/* The address of some bytes, which are in `room` if they had to be copied. NULL when that fails. */
static const char *look(const struct source *s, char *room, int64_t bytes, int64_t offset) {
    if (!s->map)
        return get(s, room, bytes, offset) ? NULL : room;
    if (offset + bytes > s->length)
        return NULL;
#ifdef MADV_POPULATE_READ
    if (bytes >= PIECE / 2) { /* one call for many pages, and not one interruption for a few of them */
        int64_t page = offset & ~(int64_t)4095;
        madvise(s->map + page, offset + bytes - page, MADV_POPULATE_READ);
    }
#endif
    return s->map + offset;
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

/* One of them, of 2, 4 or 8 bytes. */
static inline __attribute__((always_inline)) void item(char *to, const char *from, int size) {
    uint64_t x = 0;
    memcpy(&x, from, size);
    x = __builtin_bswap64(x) >> (64 - 8 * size);
    memcpy(to, &x, size);
}

/* `n` big-endian integers of 16 bits as floats, `x * times + plus`. */
static void scale(char *restrict to, const char *restrict from, int64_t n, double times, double plus) {
    for (int64_t i = 0; i < n; i++) {
        uint16_t x;
        memcpy(&x, from + 2 * i, 2);
        float y = (float)((int16_t)__builtin_bswap16(x) * times + plus);
        memcpy(to + 4 * i, &y, 4);
    }
}

/* The same as copy, but past the caches, where the machine can. */
static void stream(char *restrict to, const char *restrict from, int64_t n, int size) {
#ifdef __AVX2__
    char place[32];
    for (int i = 0; i < 32; i++)
        place[i] = (char)((i & 15) / size * size + size - 1 - (i & 15) % size);
    __m256i order = _mm256_loadu_si256((const __m256i *)place);
    int64_t first = -(uintptr_t)to & 31, bytes = n * size, i = first;
    if (first % size || first > bytes) {
        copy(to, from, n, size);
        return;
    }
    copy(to, from, first / size, size);
    for (; i + 32 <= bytes; i += 32)
        _mm256_stream_si256((__m256i *)(to + i),
                            _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(from + i)), order));
    copy(to + i, from + i, (bytes - i) / size, size);
    _mm_sfence();
#else
    copy(to, from, n, size);
#endif
}

/* Write a block that is in the cache to memory, past the caches. `to` begins where a line of 64 bytes does. */
static void pour(char *restrict to, const char *restrict block, int64_t bytes) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 64 <= bytes; i += 64)
        _mm512_stream_si512((__m512i *)(to + i), _mm512_loadu_si512(block + i));
#elif defined(__AVX2__)
    for (; i + 32 <= bytes; i += 32)
        _mm256_stream_si256((__m256i *)(to + i), _mm256_loadu_si256((const __m256i *)(block + i)));
#endif
    memcpy(to + i, block + i, bytes - i);
}

/* The same for copy, or for scale if `times` is not 0, with numbers that are made in small blocks first. Some memory
 * takes whole lines best without a pause between them. */
static void stream_blocks(char *restrict to, const char *restrict from, int64_t n, int size, double times,
                          double plus) {
    enum { BLOCK = 1024 };
    char block[BLOCK] __attribute__((aligned(64)));
    int out = times != 0 ? 4 : size;
    int64_t few = (-(uintptr_t)to & 63) / out, at = 0;
    if ((uintptr_t)to % out || few > n)
        few = n;
    while (at < n) {
        int64_t some = at < few ? few : n - at < BLOCK / out ? n - at : BLOCK / out;
        char *place = at < few ? to : block;
        if (times != 0)
            scale(place, from + at * size, some, times, plus);
        else
            copy(place, from + at * size, some, size);
        if (place == block)
            pour(to + at * out, block, some * out);
        at += some;
    }
#ifdef __AVX2__
    _mm_sfence();
#endif
}

/* Some rows of a file with rows of `stride` bytes, and of each row some fields. */
struct field {
    int64_t offset; /* in the row */
    int64_t items;
    int64_t size; /* of an item. Negative when the bytes are in the right order already */
    char *to;
    double times, plus; /* for integers of 16 bits that shall become floats. Otherwise `times` is 0 */
};

struct work {
    const struct source *source;
    int fields, way;
    int64_t start, stride, first, last;
    const struct field *field;
    int failed;
    char *large;      /* memory for a large read, or NULL */
    int64_t from, to; /* the part of the file that is there now */
};

/* The address of the next bytes of this work, as `look` says it. */
static const char *next(struct work *w, char *room, int64_t bytes, int64_t offset) {
    if (!w->large)
        return look(w->source, room, bytes, offset);
    if (offset + bytes > w->to) {
        int64_t rest = w->start + w->last * w->stride - offset, some = rest < STEP ? rest : STEP;
        if (get(w->source, w->large, some, offset))
            return NULL;
        w->from = offset, w->to = offset + some;
    }
    return w->large + (offset - w->from);
}

static void neighbours(struct work *w, char *room) {
    const struct field *f = w->field;
    int size = f->size < 0 ? 1 : (int)f->size;
    int64_t end = w->last * w->stride;
    if (size == 1 && !w->source->map) {
        int64_t at = w->first * w->stride;
        w->failed = get(w->source, f->to + at, end - at, w->start + at);
        return;
    }
    for (int64_t at = w->first * w->stride; at < end; at += PIECE) {
        int64_t n = end - at < PIECE ? end - at : PIECE;
        const char *in = next(w, room, n, w->start + at);
        if ((w->failed = !in))
            return;
        char *to = f->to + (f->times != 0 ? 2 * at : at);
        if (w->way & BLOCKS)
            stream_blocks(to, in, n / size, size, f->times, f->plus);
        else if (f->times != 0)
            scale(to, in, n / 2, f->times, f->plus);
        else
            (w->way & STREAM ? stream : copy)(to, in, n / size, size);
    }
}

/* `n` items of `bytes`, which are in the right order already, from rows of `stride` bytes. */
static void gather(char *restrict to, const char *restrict from, int64_t stride, int64_t n, int64_t bytes) {
#define ITEMS(size)                                                                                                    \
    case size:                                                                                                         \
        for (int64_t i = 0; i < n; i++)                                                                                \
            memcpy(to + i * size, from + i * stride, size);                                                            \
        break;
    switch (bytes) {
        ITEMS(1)
        ITEMS(2)
        ITEMS(4)
        ITEMS(8)
        ITEMS(16)
    default:
        for (int64_t i = 0; i < n; i++)
            memcpy(to + i * bytes, from + i * stride, bytes);
    }
#undef ITEMS
}

/* One big-endian item from each row. */
SCALAR static void pick(char *restrict to, const char *restrict from, int64_t stride, int64_t n, int size) {
    if (size == 2)
        for (int64_t i = 0; i < n; i++)
            item(to + 2 * i, from + i * stride, 2);
    else if (size == 4)
        for (int64_t i = 0; i < n; i++)
            item(to + 4 * i, from + i * stride, 4);
    else
        for (int64_t i = 0; i < n; i++)
            item(to + 8 * i, from + i * stride, 8);
}

static void *rows(void *argument) {
    struct work *w = argument;
    char piece[PIECE + 64], *room = (char *)(((uintptr_t)piece + 63) & ~(uintptr_t)63);
    if (w->fields == 1 && w->field[0].offset == 0 && w->field[0].items * llabs(w->field[0].size) == w->stride) {
        neighbours(w, room); /* as in an image */
        return NULL;
    }
    int64_t many = PIECE / w->stride;
    if (!many) {
        w->failed = 1; /* rows that do not fit are not worth a special case */
        return NULL;
    }
    for (int64_t row = w->first; row < w->last; row += many) {
        int64_t n = w->last - row < many ? w->last - row : many;
        const char *in = next(w, room, n * w->stride, w->start + row * w->stride);
        if ((w->failed = !in))
            break;
        for (int k = 0; k < w->fields; k++) {
            const struct field *f = &w->field[k];
            int size = (int)llabs(f->size);
            int64_t bytes = f->items * size;
            char *to = f->to + row * bytes;
            const char *from = in + f->offset;
            if (f->size < 0 || size == 1) {
                gather(to, from, w->stride, n, bytes);
            } else if (f->items == 1) {
                pick(to, from, w->stride, n, size);
            } else {
                for (int64_t i = 0; i < n; i++)
                    copy(to + i * bytes, from + i * w->stride, f->items, size);
            }
        }
    }
    return NULL;
}

/* 0, or -1 when something went wrong. */
int least_rows(const struct source *source, int64_t start, int64_t stride, int64_t n, const struct field *field,
               int fields, int way, int threads) {
    enum { MOST = 64 };
    pthread_t id[MOST], helper[HELPERS];
    struct work work[MOST];
    struct help part[HELPERS];
    int failed = 0, helpers = 0;
    if (source->cold && way & HELP) {
        for (; helpers < HELPERS; helpers++) {
            part[helpers] = (struct help){source, start + ((int64_t)helpers << 20), start + n * stride};
            if (pthread_create(&helper[helpers], NULL, help, &part[helpers]))
                break;
        }
    } else if (source->cold && !(way & LARGE)) {
        ahead(source, start, n * stride);
    }
    threads = threads < 1 ? 1 : threads > MOST ? MOST : threads;
    for (int k = 0; k < threads; k++)
        work[k] = (struct work){source, fields, way, start, stride, n * k / threads, n * (k + 1) / threads, field, 0,
                                source->cold && way & LARGE ? malloc(STEP) : NULL, 0, 0};
    int started = 1;
    for (; started < threads; started++)
        if (pthread_create(&id[started], NULL, rows, &work[started]))
            break;
    for (int k = started; k < threads; k++)
        rows(&work[k]);
    rows(&work[0]);
    for (int k = 1; k < started; k++)
        pthread_join(id[k], NULL);
    for (int k = 0; k < helpers; k++)
        pthread_join(helper[k], NULL);
    for (int k = 0; k < threads; k++)
        failed |= work[k].failed, free(work[k].large);
    return failed ? -1 : 0;
}

/* Those of `n` rows whose big-endian double at `offset` is greater than `least`. Returns how many there are, or -1. */
int64_t least_where(const struct source *source, int64_t start, int64_t stride, int64_t n, int64_t offset, double least,
                    const struct field *field, int fields) {
    char piece[PIECE];
    int32_t found[PIECE / 8];
    int64_t many = PIECE / stride, all = 0;
    if (!many)
        return -1;
    if (source->cold)
        ahead(source, start, n * stride);
    for (int64_t row = 0; row < n; row += many) {
        int64_t some = n - row < many ? n - row : many, matches = 0;
        const char *in = look(source, piece, some * stride, start + row * stride);
        if (!in)
            return -1;
        for (int64_t i = 0; i < some; i++) {
            double value;
            copy((char *)&value, in + i * stride + offset, 1, 8);
            found[matches] = (int32_t)i;
            matches += value > least;
        }
        for (int k = 0; k < fields; k++) {
            const struct field *f = &field[k];
            int64_t bytes = f->items * f->size;
            char *to = f->to + all * bytes;
            const char *from = in + f->offset;
            if (bytes == 8 && f->size == 8)
                for (int64_t i = 0; i < matches; i++)
                    copy(to + 8 * i, from + found[i] * stride, 1, 8);
            else if (bytes == 4 && f->size == 4)
                for (int64_t i = 0; i < matches; i++)
                    copy(to + 4 * i, from + found[i] * stride, 1, 4);
            else
                for (int64_t i = 0; i < matches; i++)
                    copy(to + i * bytes, from + found[i] * stride, f->items, (int)f->size);
        }
        all += matches;
    }
    return all;
}

/* Boxes of `height` x `width` items from an image with `across` items in a row. The size is negative when the bytes are
 * in the right order already. */
int least_boxes(const struct source *source, int64_t start, int64_t across, int item, const int64_t *corner, int64_t n,
                int64_t height, int64_t width, int way, char *to) {
    char room[1 << 16];
    int size = abs(item);
    int64_t bytes = width * size;
    if (bytes > (int64_t)sizeof room)
        return -1;
    for (int64_t k = 0; k < n && source->cold; k++) {
        int64_t at = start + (corner[2 * k] * across + corner[2 * k + 1]) * size;
        if (way & WHOLE)
            ahead(source, at, (height - 1) * across * size + bytes);
        else
            for (int64_t y = 0; y < height; y++)
                ahead(source, at + y * across * size, bytes);
    }
    for (int64_t k = 0; k < n; k++)
        for (int64_t y = 0; y < height; y++, to += bytes) {
            const char *in = look(source, room, bytes, start + ((corner[2 * k] + y) * across + corner[2 * k + 1]) * size);
            if (!in)
                return -1;
            copy(to, in, item < 0 ? bytes : width, item < 0 ? 1 : size);
        }
    return 0;
}

/* Pieces of a file, each an offset and a number of items, one after the other into `to`. The size is negative when the
 * bytes are in the right order already. */
int least_pieces(const struct source *source, const int64_t *piece, int64_t n, int item, char *to) {
    char room[1 << 16];
    int size = abs(item);
    for (int64_t k = 0; k < n && source->cold; k++)
        ahead(source, piece[2 * k], piece[2 * k + 1] * size);
    for (int64_t k = 0; k < n; k++) {
        int64_t at = piece[2 * k], left = piece[2 * k + 1] * size;
        if (item < 0 && !source->map) { /* straight to where they belong */
            if (get(source, to, left, at))
                return -1;
            to += left;
            continue;
        }
        while (left) {
            int64_t bytes = left < (int64_t)sizeof room ? left : (int64_t)sizeof room;
            const char *in = look(source, room, bytes, at);
            if (!in)
                return -1;
            copy(to, in, item < 0 ? bytes : bytes / size, item < 0 ? 1 : size);
            to += bytes, at += bytes, left -= bytes;
        }
    }
    return 0;
}

/* The same place in each of some small files, `items` big-endian numbers. A size of 1 only copies. */
int least_files(char *const *paths, int64_t files, int64_t start, int64_t items, int size, char *to) {
    char piece[PIECE];
    int64_t bytes = items * size;
    for (int64_t i = 0; i < files; i++, to += bytes) {
        struct source source = {open(paths[i], O_RDONLY | O_CLOEXEC), 0, NULL, 0};
        if (source.file < 0)
            return -1;
        int failed = 0;
        for (int64_t at = 0; at < bytes && !failed; at += PIECE) {
            int64_t some = bytes - at < PIECE ? bytes - at : PIECE;
            failed = get(&source, size == 1 ? to + at : piece, some, start + at);
            if (size > 1 && !failed)
                copy(to + at, piece, some / size, size);
        }
        if (close(source.file) || failed)
            return -1;
    }
    return 0;
}

/* A new file with a header and big-endian items. */
int least_write(const char *path, const char *header, int64_t length, const char *from, int64_t n, int size,
                int64_t padding) {
    static const char zeros[4096];
    char piece[PIECE];
    int file = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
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

/* `n` items for one field of rows. */
SCALAR static void scatter(char *restrict to, const char *restrict from, int64_t stride, int64_t n, int64_t items,
                           int size) {
#define ITEMS(bytes)                                                                                                   \
    if (items == 1 && size == bytes) {                                                                                 \
        for (int64_t i = 0; i < n; i++)                                                                                \
            item(to + i * stride, from + i * bytes, bytes);                                                            \
        return;                                                                                                        \
    }
    ITEMS(2)
    ITEMS(4)
    ITEMS(8)
#undef ITEMS
    for (int64_t i = 0; i < n; i++)
        copy(to + i * stride, from + i * items * size, items, size);
}

/* Big-endian rows from columns into a file that is there. It is the reverse of least_rows, and `to` is where a column
 * comes from. */
int least_put(const char *path, int64_t start, int64_t stride, int64_t n, const struct field *field, int fields) {
    char piece[PIECE];
    int64_t few = FIRST / stride, many = few ? PIECE / (few * stride) * few : 0;
    int file = open(path, O_WRONLY | O_CLOEXEC);
    if (file < 0)
        return -1;
    int failed = !many;
    for (int64_t row = 0; row < n && !failed; row += many) {
        int64_t end = n - row < many ? n : row + many;
        for (int64_t at = row; at < end; at += few)
            for (const struct field *f = field; f < field + fields; f++)
                scatter(piece + (at - row) * stride + f->offset, f->to + at * f->items * f->size, stride,
                        end - at < few ? end - at : few, f->items, (int)f->size);
        failed = pwrite(file, piece, (end - row) * stride, start + row * stride) != (end - row) * stride;
    }
    return close(file) || failed ? -1 : 0;
}

/* Move the bytes from `start` to `end` of a file towards its end, the last ones first. */
int least_shift(const char *path, int64_t start, int64_t end, int64_t by) {
    char piece[PIECE];
    int file = open(path, O_RDWR | O_CLOEXEC);
    if (file < 0)
        return -1;
    int failed = 0;
    while (end > start && !failed) {
        int64_t bytes = end - start < PIECE ? end - start : PIECE;
        end -= bytes;
        failed = pread(file, piece, bytes, end) != bytes || pwrite(file, piece, bytes, end + by) != bytes;
    }
    return close(file) || failed ? -1 : 0;
}

/* The sum of the big-endian words of 32 bits in a part of a file. */
int least_sum(const struct source *source, int64_t start, int64_t bytes, uint64_t *sum) {
    char room[PIECE];
    *sum = 0;
    for (int64_t at = 0; at < bytes; at += PIECE) {
        int64_t n = bytes - at < PIECE ? bytes - at : PIECE;
        const char *in = look(source, room, n, start + at);
        if (!in)
            return -1;
        uint64_t some = 0;
        for (int64_t i = 0; i < n / 4; i++) {
            uint32_t x;
            memcpy(&x, in + 4 * i, 4);
            some += __builtin_bswap32(x);
        }
        *sum += some;
    }
    return 0;
}
