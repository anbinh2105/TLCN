package tlcn.streaming.tests;

import java.io.File;
import java.io.FileInputStream;
import java.lang.management.ManagementFactory;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URI;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import org.apache.spark.SparkEnv;
import org.apache.spark.TaskContext;
import org.apache.spark.sql.api.java.UDF1;

/** Non-production executor verification helper; compilation is intentionally separate. */
public class KafkaExecutorProbe implements UDF1<Integer, String> {
    private static final String[] CLASSES = {
        "org.apache.spark.sql.kafka010.KafkaSourceProvider", "org.apache.kafka.clients.consumer.KafkaConsumer",
        "org.apache.spark.kafka010.KafkaDelegationTokenProvider", "org.apache.commons.pool2.ObjectPool",
        "org.apache.iceberg.spark.SparkCatalog", "org.apache.hadoop.fs.s3a.S3AFileSystem",
        "com.github.luben.zstd.Zstd", "net.jpountz.lz4.LZ4Factory", "org.xerial.snappy.Snappy",
        "org.slf4j.LoggerFactory", "org.apache.logging.log4j.LogManager"
    };
    private static final String[] ARTIFACTS = {
        "spark-sql-kafka-0-10_2.13-4.1.1.jar", "kafka-clients-3.9.1.jar",
        "spark-token-provider-kafka-0-10_2.13-4.1.1.jar", "commons-pool2-2.12.1.jar",
        "org.apache.iceberg_iceberg-spark-runtime-4.1_2.13-1.12.0.jar", "org.apache.hadoop_hadoop-aws-3.4.2.jar",
        "zstd-jni-1.5.7-6.jar", "lz4-java-1.8.0.jar", "snappy-java-1.1.10.8.jar", "slf4j-api-2.0.17.jar", "log4j-api-2.24.3.jar"
    };
    private static final long[] SIZES = {491694L, 9215194L, 66579L, 152289L, -1L, -1L, -1L, -1L, -1L, -1L, -1L};
    private static final String[] SHA256 = {
        "9c1ce986f548e6b1dcb0e2dfe2f253a0bc58f2232a32a0c9c6c674dd25a8570c",
        "7568b998572d256f0b7bc0afdc1b7a2588b8b08415c62ce314c864a6851ae9d9",
        "e510adc37b03d01d0a190d0dab472b5538e05eaa77454f7e9477156d7a6820ae",
        "5273c8bc8c0dca2211175c0d27efbd7228efae99689aac001a8e1ef8e872e9ef",
        null, null, null, null, null, null, null
    };

    private static final class ClassResult {
        final String name; String status = "FAIL"; String origin = "UNKNOWN"; String artifact = "UNKNOWN";
        long sizeBytes = -1L; String sha256 = "UNKNOWN";
        String artifactVerificationScope; String sizeStatus; String sha256Status;
        String definingLoader = "UNKNOWN"; String contextLoader = "UNKNOWN"; String exceptionType;
        final List<String> resources = new ArrayList<String>(); int origins; int unresolvedResources; boolean originMatch;
        boolean duplicatePass; boolean sizePass = true; boolean shaPass = true;
        ClassResult(String name) { this.name = name; int index = indexOf(name); artifactVerificationScope = index < 0 ? "UNKNOWN" : (index < 4 ? "KAFKA_PINNED" : "EXISTING_RUNTIME"); sizeStatus = index < 0 ? "FAIL" : (index < 4 ? "FAIL" : "NOT_APPLICABLE"); sha256Status = index < 0 ? "FAIL" : (index < 4 ? "FAIL" : "NOT_APPLICABLE"); }
        boolean pass() { return "PASS".equals(status) && originMatch && duplicatePass && sizePass && shaPass; }
        String json() {
            return "{\"class_name\":" + quote(name) + ",\"status\":" + quote(status)
                + ",\"defining_classloader\":" + quote(definingLoader) + ",\"context_classloader\":" + quote(contextLoader)
                + ",\"code_source\":" + quote(origin) + ",\"actual_artifact\":" + quote(artifact)
                + ",\"size_bytes\":" + sizeBytes + ",\"sha256\":" + quote(sha256)
                + ",\"artifact_verification_scope\":" + quote(artifactVerificationScope)
                + ",\"size_status\":" + quote(sizeStatus) + ",\"sha256_status\":" + quote(sha256Status)
                + ",\"resource_urls\":" + array(resources) + ",\"raw_resource_count\":" + resources.size()
                + ",\"unique_resource_count\":" + new HashSet<String>(resources).size() + ",\"distinct_origin_count\":" + origins
                + ",\"unresolved_resource_count\":" + unresolvedResources
                + ",\"duplicate_resource_status\":" + quote(duplicatePass ? "PASS" : "FAIL")
                + ",\"origin_match_status\":" + quote(originMatch ? "PASS" : "FAIL")
                + (exceptionType == null ? "" : ",\"exception_type\":" + quote(exceptionType)) + "}";
        }
    }

    @Override public String call(Integer input) {
        TaskContext task = TaskContext.get(); SparkEnv env = SparkEnv.get();
        String executorId = env == null ? null : env.executorId();
        boolean evidence = task != null && executorId != null && !executorId.trim().isEmpty() && !"driver".equalsIgnoreCase(executorId.trim());
        List<ClassResult> results = new ArrayList<ClassResult>(); boolean classesPass = true;
        for (String name : CLASSES) { ClassResult r = checkClass(name); results.add(r); classesPass &= r.pass(); }
        String javaVersion = System.getProperty("java.version");
        String sparkVersion = runtimeVersion("org.apache.spark.package$", "SPARK_VERSION");
        String scalaVersion = runtimeVersion("scala.util.Properties$", "versionNumberString");
        boolean runtimePass = javaVersion != null && ("21.0.9".equals(javaVersion) || javaVersion.startsWith("21.0.9-") || javaVersion.startsWith("21.0.9+"));
        runtimePass = runtimePass && "4.1.1".equals(sparkVersion) && "2.13.17".equals(scalaVersion);
        String host = "UNKNOWN", pid = "UNKNOWN";
        try { host = java.net.InetAddress.getLocalHost().getHostName(); pid = ManagementFactory.getRuntimeMXBean().getName().split("@", 2)[0]; } catch (Exception ignored) { }
        int partitionId = task == null ? -1 : task.partitionId();
        long taskAttemptId = task == null ? -1L : task.taskAttemptId();
        int attemptNumber = task == null ? -1 : task.attemptNumber();
        String applicationId = "UNKNOWN";
        try { if (env != null && env.conf() != null) applicationId = env.conf().get("spark.app.id", "UNKNOWN"); } catch (Exception ignored) { }
        List<String> jsonResults = new ArrayList<String>(); for (ClassResult r : results) jsonResults.add(r.json());
        return "{\"status\":" + quote(evidence && classesPass && runtimePass ? "PASS" : "FAIL")
            + ",\"input\":" + (input == null ? "null" : input.toString()) + ",\"task_context_present\":" + (task != null)
            + ",\"partition_id\":" + (task == null ? "null" : Integer.toString(partitionId)) + ",\"task_attempt_id\":" + (task == null ? "null" : Long.toString(taskAttemptId)) + ",\"attempt_number\":" + (task == null ? "null" : Integer.toString(attemptNumber)) + ",\"executor_id\":" + quote(executorId)
            + ",\"hostname\":" + quote(host) + ",\"pid\":" + quote(pid) + ",\"java_version\":" + quote(javaVersion)
            + ",\"spark_version\":" + quote(sparkVersion) + ",\"scala_version\":" + quote(scalaVersion)
            + ",\"runtime_version_status\":" + quote(runtimePass ? "PASS" : "FAIL") + ",\"application_id\":" + quote(applicationId) + ",\"executor_evidence\":" + evidence
            + ",\"class_checks\":[" + String.join(",", jsonResults) + "]}";
    }

    private static String runtimeVersion(String className, String methodName) {
        try { Class<?> type = Class.forName(className); Field module = type.getField("MODULE$"); Object target = module.get(null); Method method = type.getMethod(methodName); return String.valueOf(method.invoke(target)); }
        catch (Exception error) { return "UNKNOWN"; }
    }

    private static ClassResult checkClass(String name) {
        ClassResult out = new ClassResult(name);
        try {
            ClassLoader loader = Thread.currentThread().getContextClassLoader(); out.contextLoader = loader.getClass().getName();
            Class<?> loaded = Class.forName(name, false, loader); out.definingLoader = String.valueOf(loaded.getClassLoader());
            URL source = loaded.getProtectionDomain().getCodeSource().getLocation(); File file = localOrigin(source);
            int index = indexOf(name); out.origin = file.getAbsolutePath(); out.artifact = file.getName(); out.originMatch = index >= 0 && out.artifact.equals(ARTIFACTS[index]);
            Enumeration<URL> enumeration = loader.getResources(name.replace('.', '/') + ".class"); Set<String> origins = new HashSet<String>();
            while (enumeration.hasMoreElements()) { URL url = enumeration.nextElement(); out.resources.add(url.toString()); try { origins.add(localOrigin(url).getAbsolutePath()); } catch (Exception ignored) { out.unresolvedResources++; } }
            out.origins = origins.size(); out.duplicatePass = out.unresolvedResources == 0 && origins.size() == 1 && origins.contains(file.getAbsolutePath());
            out.sizeBytes = file.length();
            if (index < 0) { throw new IllegalArgumentException("UNKNOWN_CLASS"); }
            if (index < 4) { out.artifactVerificationScope = "KAFKA_PINNED"; out.sizePass = out.sizeBytes == SIZES[index]; out.sizeStatus = out.sizePass ? "PASS" : "FAIL"; out.sha256 = sha256(file); out.shaPass = SHA256[index].equals(out.sha256); out.sha256Status = out.shaPass ? "PASS" : "FAIL"; }
            else { out.artifactVerificationScope = "EXISTING_RUNTIME"; out.sizeStatus = "NOT_APPLICABLE"; out.sha256Status = "NOT_APPLICABLE"; }
            out.status = out.originMatch && out.duplicatePass && out.sizePass && out.shaPass ? "PASS" : "FAIL";
        } catch (LinkageError error) { out.exceptionType = error.getClass().getName(); }
        catch (Exception error) { out.exceptionType = error.getClass().getName(); }
        return out;
    }

    private static File localOrigin(URL url) throws Exception {
        if (url == null) throw new IllegalArgumentException("NULL_ORIGIN");
        URI uri = url.toURI();
        if ("jar".equalsIgnoreCase(uri.getScheme())) {
            String raw = uri.getRawSchemeSpecificPart();
            int separator = raw.indexOf("!/");
            if (separator <= 0) throw new IllegalArgumentException("MALFORMED_JAR_ORIGIN");
            String outer = raw.substring(0, separator);
            uri = URI.create(outer);
        }
        if (!uri.isAbsolute() || uri.isOpaque() || !"file".equalsIgnoreCase(uri.getScheme()) || uri.getRawQuery() != null || uri.getRawFragment() != null) {
            throw new IllegalArgumentException("NON_LOCAL_ORIGIN");
        }
        String authority = uri.getRawAuthority();
        if (authority != null && !authority.isEmpty()) {
            if (uri.getUserInfo() != null || uri.getPort() != -1 || uri.getHost() == null || !"localhost".equalsIgnoreCase(uri.getHost())) {
                throw new IllegalArgumentException("NON_LOCAL_AUTHORITY");
            }
            String rawPath = uri.getRawPath();
            if (rawPath == null || !rawPath.startsWith("/")) throw new IllegalArgumentException("NON_ABSOLUTE_LOCAL_PATH");
            uri = URI.create("file:" + rawPath);
        }
        if (uri.getRawPath() == null || !uri.getRawPath().startsWith("/")) throw new IllegalArgumentException("NON_ABSOLUTE_LOCAL_PATH");
        File file = new File(uri).getCanonicalFile();
        if (!file.isFile()) throw new IllegalArgumentException("NOT_REGULAR_FILE");
        return file;
    }

    private static int indexOf(String name) { for (int i = 0; i < CLASSES.length; i++) if (CLASSES[i].equals(name)) return i; return -1; }
    private static String sha256(File file) throws Exception { MessageDigest d = MessageDigest.getInstance("SHA-256"); byte[] b = new byte[65536]; int n; try (FileInputStream in = new FileInputStream(file)) { while ((n = in.read(b)) > 0) d.update(b, 0, n); } StringBuilder s = new StringBuilder(); for (byte v : d.digest()) s.append(String.format("%02x", v)); return s.toString(); }
    private static String array(List<String> values) { List<String> out = new ArrayList<String>(); for (String value : values) out.add(quote(value)); return "[" + String.join(",", out) + "]"; }
    private static String quote(String value) { if (value == null) return "null"; StringBuilder s = new StringBuilder("\""); for (int i = 0; i < value.length(); i++) { char c = value.charAt(i); switch (c) { case '"': s.append("\\\""); break; case '\\': s.append("\\\\"); break; case '\b': s.append("\\b"); break; case '\f': s.append("\\f"); break; case '\n': s.append("\\n"); break; case '\r': s.append("\\r"); break; case '\t': s.append("\\t"); break; default: if (c < 0x20) s.append(String.format("\\u%04x", (int)c)); else s.append(c); } } return s.append('"').toString(); }
}
