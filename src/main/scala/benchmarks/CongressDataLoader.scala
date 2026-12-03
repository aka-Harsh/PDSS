package benchmarks

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import common.COOEntry
import scala.io.Source
import org.json4s._
import org.json4s.jackson.JsonMethods._

/**
 * Load Congressional Twitter Network from JSON
 */
object CongressDataLoader {
  
  /**
   * Load Congress network from JSON and convert to COO format
   */
  def loadCongressNetwork(
    sc: SparkContext,
    jsonPath: String
  ): (RDD[COOEntry], Int, Int, Long) = {
    
    println(s"\n=== Loading Congressional Twitter Network ===")
    println(s"Source: $jsonPath")
    
    // Read JSON file
    val jsonString = Source.fromFile(jsonPath).mkString
    implicit val formats = DefaultFormats
    
    val json = parse(jsonString)
    
    // The JSON is wrapped in an array, so access first element
    val data = json(0)
    
    // Extract lists using direct JValue navigation
    val inListJson = (data \ "inList").asInstanceOf[JArray].arr
    val outListJson = (data \ "outList").asInstanceOf[JArray].arr
    val outWeightJson = (data \ "outWeight").asInstanceOf[JArray].arr
    val usernamesJson = (data \ "usernameList").asInstanceOf[JArray].arr
    
    // Convert JArray to Scala types manually
    val outList = outListJson.map { jval =>
      jval.asInstanceOf[JArray].arr.map {
        case JInt(n) => n.toInt
        case _ => 0
      }
    }
    
    val outWeights = outWeightJson.map { jval =>
      jval.asInstanceOf[JArray].arr.map {
        case JDouble(d) => d
        case JInt(n) => n.toDouble
        case _ => 0.0
      }
    }
    
    val usernames = usernamesJson.map {
      case JString(s) => s
      case _ => ""
    }
    
    val numNodes = outList.length
    
    println(f"Network size: $numNodes nodes (Congress members)")
    
    // Convert to COO format (from outList representation)
    val cooEntries = outList.zipWithIndex.flatMap { case (neighbors, fromNode) =>
      neighbors.zip(outWeights(fromNode)).map { case (toNode, weight) =>
        COOEntry(fromNode, toNode, weight)
      }
    }
    
    val cooRDD = sc.parallelize(cooEntries)
    val numEdges = cooEntries.length.toLong
    
    val sparsity = numEdges.toDouble / (numNodes.toLong * numNodes)
    
    println(f"Edges: $numEdges")
    println(f"Sparsity: ${sparsity * 100}%.4f%%")
    println(f"Avg degree: ${numEdges.toDouble / numNodes}%.2f")
    println(f"Sample users: ${usernames.take(5).mkString(", ")}")
    
    (cooRDD, numNodes, numNodes, numEdges)
  }
  
  /**
   * Create a dense vector for SpMV testing
   * (e.g., initial influence scores)
   */
  def createInfluenceVector(numNodes: Int): Array[Double] = {
    // Initialize with equal influence
    Array.fill(numNodes)(1.0 / numNodes)
  }
  
  /**
   * Get usernames for interpretation
   */
  def getUsernames(jsonPath: String): List[String] = {
    val jsonString = Source.fromFile(jsonPath).mkString
    implicit val formats = DefaultFormats
    val json = parse(jsonString)
    
    val data = json(0)
    val usernamesJson = (data \ "usernameList").asInstanceOf[JArray].arr
    
    usernamesJson.map {
      case JString(s) => s
      case _ => ""
    }.toList
  }
}