#include <cstdio>

// 每个变体 .cu 定义该入口
int invariant_main(int argc, char** argv);

int main(int argc, char** argv) {
  int rc = invariant_main(argc, argv);
  if (rc != 0) std::fprintf(stderr, "[main] variant exited with %d\n", rc);
  return rc;
}
