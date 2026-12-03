package optimizations

import org.apache.spark.Partitioner

class RowPartitioner(override val numPartitions: Int) extends Partitioner {
  
  override def getPartition(key: Any): Int = {
    key match {
      case row: Int => 
        math.abs(row.hashCode() % numPartitions)
      
      case (row: Int, _) => 
        math.abs(row.hashCode() % numPartitions)
      
      case _ => 
        math.abs(key.hashCode() % numPartitions)
    }
  }
  
  override def equals(other: Any): Boolean = other match {
    case p: RowPartitioner => p.numPartitions == numPartitions
    case _ => false
  }
  
  override def hashCode(): Int = numPartitions
}

class ColumnPartitioner(override val numPartitions: Int) extends Partitioner {
  
  override def getPartition(key: Any): Int = {
    key match {
      case col: Int => 
        math.abs(col.hashCode() % numPartitions)
      
      case (_, col: Int) => 
        math.abs(col.hashCode() % numPartitions)
      
      case _ => 
        math.abs(key.hashCode() % numPartitions)
    }
  }
  
  override def equals(other: Any): Boolean = other match {
    case p: ColumnPartitioner => p.numPartitions == numPartitions
    case _ => false
  }
  
  override def hashCode(): Int = numPartitions
}

class RangeRowPartitioner(
  override val numPartitions: Int,
  val maxRow: Int  // ADD val keyword here
) extends Partitioner {
  
  private val rangeSize = math.ceil(maxRow.toDouble / numPartitions).toInt
  
  override def getPartition(key: Any): Int = {
    key match {
      case row: Int => 
        math.min(row / rangeSize, numPartitions - 1)
      
      case (row: Int, _) => 
        math.min(row / rangeSize, numPartitions - 1)
      
      case _ => 
        math.abs(key.hashCode() % numPartitions)
    }
  }
  
  override def equals(other: Any): Boolean = other match {
    case p: RangeRowPartitioner => 
      p.numPartitions == numPartitions && p.maxRow == maxRow
    case _ => false
  }
  
  override def hashCode(): Int = 31 * numPartitions + maxRow
}

object CustomPartitioners {
  
  def choosePartitioner(
    operationType: String,
    numPartitions: Int,
    maxDimension: Int = 0
  ): Partitioner = {
    
    operationType.toLowerCase match {
      case "spmv" | "spmm_row" => 
        new RowPartitioner(numPartitions)
      
      case "column" => 
        new ColumnPartitioner(numPartitions)
      
      case "range" if maxDimension > 0 => 
        new RangeRowPartitioner(numPartitions, maxDimension)
      
      case _ => 
        new RowPartitioner(numPartitions)
    }
  }
  
  def explainPartitioner(operationType: String): String = {
    operationType.toLowerCase match {
      case "spmv" =>
        """RowPartitioner: Groups matrix entries by row.
          |Benefits: Co-locates all entries in same row, reducing shuffle
          |during aggregation in SpMV operations.""".stripMargin
      
      case "spmm_row" =>
        """RowPartitioner: Partitions result matrix by row.
          |Benefits: Enables parallel row-wise computation without
          |inter-partition communication.""".stripMargin
      
      case "range" =>
        """RangeRowPartitioner: Divides rows into equal-sized ranges.
          |Benefits: Better load balancing for skewed sparsity patterns,
          |predictable data distribution.""".stripMargin
      
      case _ =>
        "Default hash partitioner"
    }
  }
}