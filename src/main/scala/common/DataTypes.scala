package common

// Shared data types used across all modules
case class COOEntry(row: Int, col: Int, value: Double)
case class SparseVectorEntry(index: Int, value: Double)