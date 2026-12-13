add_imex_dialect_library(IMEXRegionDialect
  RegionOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/imex/Dialect/Region

  DEPENDS
  MLIRRegionIncGen
  MLIRRegionOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
)
