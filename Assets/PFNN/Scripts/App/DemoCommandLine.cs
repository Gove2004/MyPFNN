using System;
using System.Globalization;
using UnityEngine;

namespace PFNNDemo
{
    /// <summary>Parsed <c>-pfnn*</c> switches shared by editor and player code.</summary>
    public static class DemoCommandLine
    {
        public static bool HasFlag(string flag)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
                if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
                    return true;
            return false;
        }

        public static int Int(string flag, int fallback)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i + 1 < args.Length; i++)
            {
                if (!string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
                    continue;
                if (int.TryParse(args[i + 1], out int value)) return value;
            }
            return fallback;
        }

        public static float Float(string flag, float fallback)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i + 1 < args.Length; i++)
            {
                if (!string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
                    continue;
                if (float.TryParse(args[i + 1], NumberStyles.Float,
                                   CultureInfo.InvariantCulture, out float value))
                    return value;
            }
            return fallback;
        }

        public static string String(string flag, string fallback)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i + 1 < args.Length; i++)
            {
                if (!string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
                    continue;
                return args[i + 1];
            }
            return fallback;
        }
    }
}
