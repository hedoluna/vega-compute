import com.fft.core.FFTResult;
import com.fft.utils.FFTUtils;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import java.util.stream.IntStream;

public class Ref {
    static volatile double sink;

    public static void main(String[] args) throws Exception {
        for (int n : new int[] {1024, 4096, 16384, 65536}) {
            DoubleBuffer in = ByteBuffer.wrap(Files.readAllBytes(Path.of("data/in_" + n + ".bin")))
                    .order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();
            double[] re = new double[n], im = new double[n];
            in.get(re).get(im);
            double[] out = FFTUtils.fft(re, im, true).getInterleavedResult();
            ByteBuffer b = ByteBuffer.allocate(out.length * 8).order(ByteOrder.LITTLE_ENDIAN);
            b.asDoubleBuffer().put(out);
            Files.write(Path.of("data/java_" + n + ".bin"), b.array());

            for (int i = 0; i < 10000; i++) sink = FFTUtils.fft(re, im, true).getRealAt(1);
            for (int batch : new int[] {1, 64, 1024}) {
                if ((long) batch * n > (1 << 22)) continue;
                for (boolean parallel : new boolean[] {false, true}) {
                    if (parallel && batch == 1) continue;
                    int inner = batch == 1 ? Math.max(1, (1 << 20) / n) : 1;
                    double[] times = new double[9];
                    for (int rep = -3; rep < times.length; rep++) {
                        long t = System.nanoTime();
                        for (int k = 0; k < inner; k++) {
                            IntStream s = IntStream.range(0, batch);
                            if (parallel) s = s.parallel();
                            sink = s.mapToDouble(j -> FFTUtils.fft(re, im, true).getRealAt(1)).sum();
                        }
                        if (rep >= 0) times[rep] = (System.nanoTime() - t) / 1e6 / inner;
                    }
                    Arrays.sort(times);
                    System.out.println("java," + n + "," + batch + "," + (parallel ? "parallel" : "single") + "," + times[4]);
                }
            }
        }
        System.out.println("impl: " + FFTUtils.getImplementationInfo(65536));
    }
}
