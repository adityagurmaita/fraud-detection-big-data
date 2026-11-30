"""UNTESTED sketch of the Spark Structured Streaming part of the design.

This file was NOT run on a cluster for the project. It needs a Kafka broker,
a Spark installation with the Kafka connector and a saved MLlib model.
The tested, runnable part of the project is run_experiment.py.
"""
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType
from pyspark.ml import PipelineModel

schema = StructType([StructField("account_id", StringType()), StructField("amount", DoubleType()),
                     StructField("event_time", TimestampType())])
spark = SparkSession.builder.appName("fraud-stream").getOrCreate()
model = PipelineModel.load("hdfs:///models/fraud_lr_latest")
raw = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", "broker1:9092")
       .option("subscribe", "payments").load())
events = (raw.select(F.from_json(F.col("value").cast("string"), schema).alias("e")).select("e.*")
          .withWatermark("event_time", "2 minutes"))
scored = model.transform(events)
(scored.filter(F.col("probability")[1] > 0.20).selectExpr("to_json(struct(*)) AS value")
 .writeStream.format("kafka").option("kafka.bootstrap.servers", "broker1:9092")
 .option("topic", "fraud-alerts").option("checkpointLocation", "hdfs:///chk/fraud").start())
