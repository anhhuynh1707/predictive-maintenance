import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.parquet.example.data.Group;
import org.apache.parquet.hadoop.ParquetReader;
import org.apache.parquet.hadoop.example.GroupReadSupport;

final class ParquetRows {
    public static void main(String[] files) throws Exception {
        Configuration configuration = new Configuration();
        configuration.set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem");
        ObjectMapper json = new ObjectMapper();
        PrintWriter output = new PrintWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8), true);
        for (String file : files) {
            try (ParquetReader<Group> reader = ParquetReader.builder(
                    new GroupReadSupport(), new Path(file)).withConf(configuration).build()) {
                Group row;
                while ((row = reader.read()) != null) {
                    Map<String, Object> values = new LinkedHashMap<>();
                    for (int i = 0; i < row.getType().getFieldCount(); i++) {
                        var field = row.getType().getType(i);
                        int count = row.getFieldRepetitionCount(i);
                        if (!field.isPrimitive() || count > 1) {
                            throw new IllegalArgumentException("Only scalar Parquet fields are supported: " + field);
                        }
                        values.put(field.getName(), count == 0 ? null :
                            switch (field.asPrimitiveType().getPrimitiveTypeName()) {
                                case BOOLEAN -> row.getBoolean(i, 0);
                                case INT32 -> row.getInteger(i, 0);
                                case INT64 -> row.getLong(i, 0);
                                case FLOAT -> row.getFloat(i, 0);
                                case DOUBLE -> row.getDouble(i, 0);
                                case BINARY, FIXED_LEN_BYTE_ARRAY -> row.getBinary(i, 0).toStringUsingUTF8();
                                default -> throw new IllegalArgumentException("Unsupported primitive " + field);
                            });
                    }
                    output.println(json.writeValueAsString(values));
                    if (output.checkError()) {
                        throw new java.io.IOException("Could not write Parquet JSON row");
                    }
                }
            }
        }
    }
}
