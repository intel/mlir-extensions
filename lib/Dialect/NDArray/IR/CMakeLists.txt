add_imex_dialect_library(IMEXNDArrayDialect
  NDArrayOps.cpp
  SubviewOp.cpp
  InsertSliceOp.cpp
  LinSpaceOp.cpp
  DeleteOp.cpp
  CastElemTypeOp.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/mlir/Dialect/NDArray

  DEPENDS
  MLIRNDArrayIncGen
  MLIRNDArrayOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRTensorDialect
)
