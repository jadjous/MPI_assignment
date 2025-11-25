#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define WIDTH  640
#define HEIGHT 480
#define MAX_ITER 255

#define MASTER   0
#define WORK_TAG 1
#define STOP_TAG 2

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c) {
    double zr = 0.0, zi = 0.0;
    int iter = 0;

    while (zr * zr + zi * zi <= 4.0 && iter < MAX_ITER) {
        double tmp = zr * zr - zi * zi + c.real;
        zi = 2.0 * zr * zi + c.imag;
        zr = tmp;
        iter++;
    }
    return iter;
}

void save_pgm(const char *filename, int image[HEIGHT][WIDTH]) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        perror("fopen");
        return;
    }
    fprintf(f, "P2\n%d %d\n255\n", WIDTH, HEIGHT);
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            fprintf(f, "%d ", image[i][j]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
}

int main(int argc, char *argv[]) {
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == MASTER) {
            fprintf(stderr,
                "Dynamic version needs at least 2 processes "
                "(1 master + 1 worker).\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (rank == MASTER) {
        /* MASTER PROCESS */
        int (*image)[WIDTH] =
            (int (*)[WIDTH])malloc(HEIGHT * WIDTH * sizeof(int));
        if (!image) {
            fprintf(stderr, "Master: failed to allocate image\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        int next_row = 0;
        int active_workers = size - 1;
        MPI_Status status;

        double t_start = MPI_Wtime();

        /* Seed each worker with one initial row (if available) */
        for (int w = 1; w < size && next_row < HEIGHT; w++) {
            MPI_Send(&next_row, 1, MPI_INT, w, WORK_TAG, MPI_COMM_WORLD);
            next_row++;
        }

        while (active_workers > 0) {
            int row_index;
            int row_buffer[WIDTH];

            /* Receive completed row index */
            MPI_Recv(&row_index, 1, MPI_INT, MPI_ANY_SOURCE,
                     MPI_ANY_TAG, MPI_COMM_WORLD, &status);
            int worker = status.MPI_SOURCE;

            /* Receive row data */
            MPI_Recv(row_buffer, WIDTH, MPI_INT, worker,
                     MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            /* Store the row */
            for (int j = 0; j < WIDTH; j++) {
                image[row_index][j] = row_buffer[j];
            }

            /* Give worker new row or tell it to stop */
            if (next_row < HEIGHT) {
                MPI_Send(&next_row, 1, MPI_INT, worker,
                         WORK_TAG, MPI_COMM_WORLD);
                next_row++;
            } else {
                MPI_Send(&next_row, 1, MPI_INT, worker,
                         STOP_TAG, MPI_COMM_WORLD);
                active_workers--;
            }
        }

        double t_end = MPI_Wtime();
        double total_time = t_end - t_start;

        printf("Dynamic scheduling time: %f s\n", total_time);
        save_pgm("mandelbrot_dynamic.pgm", image);
        free(image);
    } else {
        /* WORKER PROCESSES */
        struct complex c;
        int row_index;
        int row_buffer[WIDTH];
        MPI_Status status;

        while (1) {
            MPI_Recv(&row_index, 1, MPI_INT, MASTER,
                     MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            if (status.MPI_TAG == STOP_TAG) {
                /* No more work */
                break;
            }

            /* Compute this row */
            for (int j = 0; j < WIDTH; j++) {
                c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
                c.imag = (row_index - HEIGHT / 2.0) * 4.0 / HEIGHT;
                row_buffer[j] = cal_pixel(c);
            }

            /* Send back row index and data */
            MPI_Send(&row_index, 1, MPI_INT, MASTER, 0, MPI_COMM_WORLD);
            MPI_Send(row_buffer, WIDTH, MPI_INT, MASTER, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return 0;
}
