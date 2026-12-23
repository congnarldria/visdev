#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* OpenCV 5 預設連通標號：4 連通用 Bolelli 4C，8 連通用 Spaghetti。最終標號依臨時根的建立順序重編，不是單純由左到右第一次出現。 */

static int ccl_find_root(const int* parent, int index)
{
    int root = index;
    while (parent[root] < root)
        root = parent[root];
    return root;
}

static void ccl_set_root(int* parent, int index, int root)
{
    while (parent[index] < index) {
        int next = parent[index];
        parent[index] = root;
        index = next;
    }
    parent[index] = root;
}

static int ccl_union(int* parent, int left, int right)
{
    int root = ccl_find_root(parent, left);
    if (left != right) {
        int root_right = ccl_find_root(parent, right);
        if (root > root_right)
            root = root_right;
        ccl_set_root(parent, right, root);
    }
    ccl_set_root(parent, left, root);
    return root;
}

static int ccl_flatten(int* parent, int length)
{
    int next = 1;
    int index;
    for (index = 1; index < length; index++) {
        if (parent[index] < index)
            parent[index] = parent[parent[index]];
        else {
            parent[index] = next;
            next++;
        }
    }
    return next;
}

/* 4 連通 Bolelli：逐列掃描，新標號在需要時建立，最後依臨時根順序重編。 */
static int ccl_bolelli4(const uint8_t* mask, int width, int height, int32_t* labels, int* count)
{
    size_t length = ((size_t)height * (size_t)width + 1) / 2 + 1;
    int* parent = (int*)calloc(length, sizeof(int));
    int unique = 1;
    int row;
    int col;
    if (!parent)
        return -1;
    parent[0] = 0;
    memset(labels, 0, (size_t)width * (size_t)height * sizeof(int32_t));
    col = -1;
    goto fl_tree_0;
fl_tree_0:
    if ((col += 1) >= width)
        goto fl_break;
    if (mask[col] > 0) {
        labels[col] = unique;
        parent[unique] = unique;
        unique++;
        goto fl_tree_1;
    }
    labels[col] = 0;
    goto fl_tree_0;
fl_tree_1:
    if ((col += 1) >= width)
        goto fl_break;
    if (mask[col] > 0) {
        labels[col] = labels[col - 1];
        goto fl_tree_1;
    }
    labels[col] = 0;
    goto fl_tree_0;
fl_break:
    for (row = 1; row < height; row++) {
        const uint8_t* img_row = mask + row * width;
        const uint8_t* img_row_prev = mask + (row - 1) * width;
        int32_t* img_labels_row = labels + row * width;
        const int32_t* img_labels_row_prev = labels + (row - 1) * width;
        col = -1;
        goto cl_tree_0;
cl_tree_0:
        if ((col += 1) >= width)
            goto cl_break;
        if (img_row[col] > 0) {
            if (img_row_prev[col] > 0) {
                img_labels_row[col] = img_labels_row_prev[col];
                goto cl_tree_1;
            }
            img_labels_row[col] = unique;
            parent[unique] = unique;
            unique++;
            goto cl_tree_1;
        }
        img_labels_row[col] = 0;
        goto cl_tree_0;
cl_tree_1:
        if ((col += 1) >= width)
            goto cl_break;
        if (img_row[col] > 0) {
            if (img_row_prev[col] > 0) {
                img_labels_row[col] = ccl_union(parent, img_labels_row_prev[col], img_labels_row[col - 1]);
                goto cl_tree_1;
            }
            img_labels_row[col] = img_labels_row[col - 1];
            goto cl_tree_1;
        }
        img_labels_row[col] = 0;
        goto cl_tree_0;
cl_break:
        ;
    }
    {
        int nlabels = ccl_flatten(parent, unique);
        int index;
        int pixels = width * height;
        for (index = 0; index < pixels; index++)
            labels[index] = parent[labels[index]];
        *count = nlabels;
    }
    free(parent);
    return 0;
}

/* 8 連通 Spaghetti：以 2×2 區塊建立臨時標號，決策樹與 OpenCV 5 相同。 */
static int ccl_bolelli8(const uint8_t* mask, int width, int height, int32_t* labels, int* count)
{
    int e_rows = height & -2;
    int o_rows = height % 2 == 1;
    int e_cols = width & -2;
    int o_cols = width % 2 == 1;
    size_t length = (size_t)((height + 1) / 2) * (size_t)((width + 1) / 2) + 1;
    int* P = (int*)calloc(length, sizeof(int));
    int lunique = 1;
    int r;
    int c;
    if (!P)
        return -1;
    memset(labels, 0, (size_t)width * (size_t)height * sizeof(int32_t));

#define CONDITION_B img_row_prev_prev[c - 1] > 0
#define CONDITION_C img_row_prev_prev[c] > 0
#define CONDITION_D img_row_prev_prev[c + 1] > 0
#define CONDITION_E img_row_prev_prev[c + 2] > 0
#define CONDITION_G img_row_prev[c - 2] > 0
#define CONDITION_H img_row_prev[c - 1] > 0
#define CONDITION_I img_row_prev[c] > 0
#define CONDITION_J img_row_prev[c + 1] > 0
#define CONDITION_K img_row_prev[c + 2] > 0
#define CONDITION_M img_row[c - 2] > 0
#define CONDITION_N img_row[c - 1] > 0
#define CONDITION_O img_row[c] > 0
#define CONDITION_P img_row[c + 1] > 0
#define CONDITION_R img_row_fol[c - 1] > 0
#define CONDITION_S img_row_fol[c] > 0
#define CONDITION_T img_row_fol[c + 1] > 0
#define ACTION_1 img_labels_row[c] = 0;
#define ACTION_2 img_labels_row[c] = lunique; P[lunique] = lunique; lunique = lunique + 1;
#define ACTION_3 img_labels_row[c] = img_labels_row_prev_prev[c - 2];
#define ACTION_4 img_labels_row[c] = img_labels_row_prev_prev[c];
#define ACTION_5 img_labels_row[c] = img_labels_row_prev_prev[c + 2];
#define ACTION_6 img_labels_row[c] = img_labels_row[c - 2];
#define ACTION_7 img_labels_row[c] = ccl_union(P, img_labels_row_prev_prev[c - 2], img_labels_row_prev_prev[c]);
#define ACTION_8 img_labels_row[c] = ccl_union(P, img_labels_row_prev_prev[c - 2], img_labels_row_prev_prev[c + 2]);
#define ACTION_9 img_labels_row[c] = ccl_union(P, img_labels_row_prev_prev[c - 2], img_labels_row[c - 2]);
#define ACTION_10 img_labels_row[c] = ccl_union(P, img_labels_row_prev_prev[c], img_labels_row_prev_prev[c + 2]);
#define ACTION_11 img_labels_row[c] = ccl_union(P, img_labels_row_prev_prev[c], img_labels_row[c - 2]);
#define ACTION_12 img_labels_row[c] = ccl_union(P, img_labels_row_prev_prev[c + 2], img_labels_row[c - 2]);
#define ACTION_13 img_labels_row[c] = ccl_union(P, ccl_union(P, img_labels_row_prev_prev[c - 2], img_labels_row_prev_prev[c]), img_labels_row_prev_prev[c + 2]);
#define ACTION_14 img_labels_row[c] = ccl_union(P, ccl_union(P, img_labels_row_prev_prev[c - 2], img_labels_row_prev_prev[c]), img_labels_row[c - 2]);
#define ACTION_15 img_labels_row[c] = ccl_union(P, ccl_union(P, img_labels_row_prev_prev[c - 2], img_labels_row_prev_prev[c + 2]), img_labels_row[c - 2]);
#define ACTION_16 img_labels_row[c] = ccl_union(P, ccl_union(P, img_labels_row_prev_prev[c], img_labels_row_prev_prev[c + 2]), img_labels_row[c - 2]);

    if (height == 1) {
        const uint8_t* img_row = mask;
        int32_t* img_labels_row = labels;
        int w = width;
        c = -2;
#include "ccl_bolelli_forest_singleline.inc.hpp"
    } else {
        {
            const uint8_t* img_row = mask;
            const uint8_t* img_row_fol = mask + width;
            int32_t* img_labels_row = labels;
            int w = width;
            c = -2;
#include "ccl_bolelli_forest_firstline.inc.hpp"
        }
        for (r = 2; r < e_rows; r += 2) {
            const uint8_t* img_row = mask + r * width;
            const uint8_t* img_row_prev = mask + (r - 1) * width;
            const uint8_t* img_row_prev_prev = mask + (r - 2) * width;
            const uint8_t* img_row_fol = mask + (r + 1) * width;
            int32_t* img_labels_row = labels + r * width;
            int32_t* img_labels_row_prev_prev = labels + (r - 2) * width;
            int w = width;
            c = -2;
            goto tree_0;
#include "ccl_bolelli_forest.inc.hpp"
        }
        if (o_rows) {
            r = height - 1;
            const uint8_t* img_row = mask + r * width;
            const uint8_t* img_row_prev = mask + (r - 1) * width;
            const uint8_t* img_row_prev_prev = mask + (r - 2) * width;
            int32_t* img_labels_row = labels + r * width;
            int32_t* img_labels_row_prev_prev = labels + (r - 2) * width;
            int w = width;
            c = -2;
#include "ccl_bolelli_forest_lastline.inc.hpp"
        }
    }

#undef ACTION_1
#undef ACTION_2
#undef ACTION_3
#undef ACTION_4
#undef ACTION_5
#undef ACTION_6
#undef ACTION_7
#undef ACTION_8
#undef ACTION_9
#undef ACTION_10
#undef ACTION_11
#undef ACTION_12
#undef ACTION_13
#undef ACTION_14
#undef ACTION_15
#undef ACTION_16
#undef CONDITION_B
#undef CONDITION_C
#undef CONDITION_D
#undef CONDITION_E
#undef CONDITION_G
#undef CONDITION_H
#undef CONDITION_I
#undef CONDITION_J
#undef CONDITION_K
#undef CONDITION_M
#undef CONDITION_N
#undef CONDITION_O
#undef CONDITION_P
#undef CONDITION_R
#undef CONDITION_S
#undef CONDITION_T

    {
        int nlabels = ccl_flatten(P, lunique);
        r = 0;
        for (; r < e_rows; r += 2) {
            const uint8_t* img_row = mask + r * width;
            const uint8_t* img_row_fol = mask + (r + 1) * width;
            int32_t* img_labels_row = labels + r * width;
            int32_t* img_labels_row_fol = labels + (r + 1) * width;
            for (c = 0; c < e_cols; c += 2) {
                int iLabel = img_labels_row[c];
                if (iLabel > 0) {
                    iLabel = P[iLabel];
                    img_labels_row[c] = img_row[c] > 0 ? iLabel : 0;
                    img_labels_row[c + 1] = img_row[c + 1] > 0 ? iLabel : 0;
                    img_labels_row_fol[c] = img_row_fol[c] > 0 ? iLabel : 0;
                    img_labels_row_fol[c + 1] = img_row_fol[c + 1] > 0 ? iLabel : 0;
                } else {
                    img_labels_row[c] = 0;
                    img_labels_row[c + 1] = 0;
                    img_labels_row_fol[c] = 0;
                    img_labels_row_fol[c + 1] = 0;
                }
            }
            if (o_cols) {
                int iLabel = img_labels_row[c];
                if (iLabel > 0) {
                    iLabel = P[iLabel];
                    img_labels_row[c] = img_row[c] > 0 ? iLabel : 0;
                    img_labels_row_fol[c] = img_row_fol[c] > 0 ? iLabel : 0;
                } else {
                    img_labels_row[c] = 0;
                    img_labels_row_fol[c] = 0;
                }
            }
        }
        if (o_rows) {
            const uint8_t* img_row = mask + r * width;
            int32_t* img_labels_row = labels + r * width;
            for (c = 0; c < e_cols; c += 2) {
                int iLabel = img_labels_row[c];
                if (iLabel > 0) {
                    iLabel = P[iLabel];
                    img_labels_row[c] = img_row[c] > 0 ? iLabel : 0;
                    img_labels_row[c + 1] = img_row[c + 1] > 0 ? iLabel : 0;
                } else {
                    img_labels_row[c] = 0;
                    img_labels_row[c + 1] = 0;
                }
            }
            if (o_cols) {
                int iLabel = img_labels_row[c];
                if (iLabel > 0) {
                    iLabel = P[iLabel];
                    img_labels_row[c] = img_row[c] > 0 ? iLabel : 0;
                } else {
                    img_labels_row[c] = 0;
                }
            }
        }
        *count = nlabels;
    }
    free(P);
    return 0;
}

/* 依 OpenCV 5 預設演算法做連通標號。 */
int vizion_ccl_bolelli(const uint8_t* mask, int width, int height, int connectivity, int32_t* labels, int* count)
{
    if (!mask || !labels || !count || width < 1 || height < 1)
        return -1;
    if (connectivity == 4)
        return ccl_bolelli4(mask, width, height, labels, count);
    if (connectivity == 8)
        return ccl_bolelli8(mask, width, height, labels, count);
    return -1;
}
