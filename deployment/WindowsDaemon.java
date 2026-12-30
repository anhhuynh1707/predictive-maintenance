// Run only a project-owned Hadoop or Spark daemon, with a private stop-file
// handshake. System.exit(0) invokes the JVM's registered shutdown hooks.
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Set;

final class WindowsDaemon {
    private static final Set<String> ALLOWED_CLASSES = Set.of(
        "org.apache.hadoop.hdfs.server.namenode.NameNode",
        "org.apache.hadoop.hdfs.server.datanode.DataNode",
        "org.apache.spark.deploy.master.Master",
        "org.apache.spark.deploy.worker.Worker"
    );

    public static void main(String[] args) throws Exception {
        if (args.length < 4 || !ALLOWED_CLASSES.contains(args[0])
                || !args[3].matches("[0-9a-f]{32}")) {
            throw new IllegalArgumentException("Invalid managed daemon arguments");
        }
        Path stop = Path.of(args[1]);
        Path ack = Path.of(args[2]);
        String token = args[3];
        if (Files.exists(stop) || Files.exists(ack)) {
            throw new IllegalStateException("Stop-control files must not exist at daemon startup");
        }
        Thread watcher = new Thread(() -> {
            try {
                while (true) {
                    if (Files.isRegularFile(stop) && Files.readString(stop).equals(token)) {
                        Files.writeString(ack, token, StandardOpenOption.CREATE_NEW);
                        System.exit(0);
                    }
                    Thread.sleep(200);
                }
            } catch (Exception failure) {
                System.err.println("Managed daemon stop watcher failed: " + failure);
            }
        }, "project-managed-shutdown");
        watcher.setDaemon(true);
        watcher.start();
        Method main = Class.forName(args[0]).getMethod("main", String[].class);
        main.invoke(null, (Object) Arrays.copyOfRange(args, 4, args.length));
    }
}
